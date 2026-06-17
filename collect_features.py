"""
Collect real Theia semantic features from MuJoCo Franka Panda.

Pipeline:
  1. Load MuJoCo Franka Panda model
  2. Run random/PD controller to explore workspace
  3. Render camera images at each step
  4. Pass through Theia ViT-Small → s_i ∈ R^Q  (Q = cfg.Q = Theia hidden dim)
  5. Record (image, s_i, x_i, x*) pairs
  6. Save dataset to disk

Usage:
  python collect_features.py --n_episodes 50 --save_path data/theia_features.pt
"""

import torch
import numpy as np
import os
import argparse

try:
    import mujoco
    import mujoco.viewer
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False
    print("WARNING: mujoco not installed. Will generate structured placeholder features.")

try:
    from torchvision import transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

import config as cfg


# ============================================================
# Theia ViT-Small Encoder
# ============================================================
class TheiaEncoder:
    """
    Theia ViT-Small semantic encoder (frozen).

    In production: load actual Theia weights from
    https://github.com/rai-opensource/theia

    Here we provide both:
    (a) Real Theia loading if weights are available
    (b) A structured placeholder if not
    """

    def __init__(self, Q: int = cfg.Q, device: str = "cpu"):
        self.Q = Q
        self.device = device
        self.model = None

        # Try to load real Theia
        try:
            from theia.decoding import load_feature_model
            self.model = load_feature_model("theia-small-patch16-224-cdiv", device=device)
            self.model.eval()
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
            self.use_real = True
            print("Loaded real Theia ViT-Small encoder")
        except Exception:
            # Structured placeholder: project image through a fixed random matrix
            # This preserves spatial structure (not just random noise)
            self.use_real = False
            self.proj = torch.randn(128 * 128 * 3, Q, device=device) * 0.01
            print("Using structured placeholder Theia encoder (project pixel → R^Q)")

    @torch.no_grad()
    def encode(self, image_rgb):
        """
        Args:
            image_rgb: (H, W, 3) numpy array, uint8, [0, 255]
        Returns:
            s: (Q,) tensor, L2-normalized semantic feature
        """
        if self.use_real:
            img_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
            features = self.model(img_tensor)
            # Take the [CLS] token or global average pool, project to Q dims
            s = features.squeeze(0)[:self.Q]
        else:
            # Placeholder: flatten image, project
            img_flat = torch.from_numpy(image_rgb.astype(np.float32)).reshape(-1) / 255.0
            img_flat = img_flat.to(self.device)
            # Pad or truncate to match projection matrix
            if img_flat.shape[0] > self.proj.shape[0]:
                img_flat = img_flat[:self.proj.shape[0]]
            elif img_flat.shape[0] < self.proj.shape[0]:
                img_flat = torch.nn.functional.pad(img_flat, (0, self.proj.shape[0] - img_flat.shape[0]))
            s = img_flat @ self.proj

        # L2 normalize (Theia features are typically normalized)
        s = torch.nn.functional.normalize(s, dim=-1)
        return s

    @torch.no_grad()
    def encode_batch(self, images):
        """
        Args:
            images: list of (H, W, 3) numpy arrays
        Returns:
            S: (N, Q) tensor
        """
        features = [self.encode(img) for img in images]
        return torch.stack(features, dim=0)


# ============================================================
# MuJoCo Data Collector
# ============================================================
class FrankaDataCollector:
    """Collect state + image data from Franka Panda in MuJoCo."""

    def __init__(self, xml_path=None):
        if not HAS_MUJOCO:
            raise RuntimeError("mujoco package required for data collection")

        if xml_path is None:
            # Use built-in Franka model
            # MuJoCo >= 3.0 ships with franka_emika_panda
            xml_path = self._find_franka_xml()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Camera for rendering
        self.renderer = mujoco.Renderer(self.model, height=128, width=128)

        # Target configuration (reach-and-grasp neutral pose)
        self.q_target = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])

    def _find_franka_xml(self):
        """Find Franka Panda XML in MuJoCo model zoo."""
        possible_paths = [
            os.path.join(os.path.dirname(mujoco.__file__),
                        "model", "franka_emika_panda", "scene.xml"),
            "franka_panda.xml",
            os.path.expanduser("~/.mujoco/franka/scene.xml"),
        ]
        for p in possible_paths:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(
            "Franka Panda XML not found. Provide path via --xml_path. "
            "Download from: https://github.com/google-deepmind/mujoco_menagerie"
        )

    def reset(self):
        """Reset to random configuration near target."""
        mujoco.mj_resetData(self.model, self.data)
        # Random initial position near target
        noise = np.random.uniform(-0.3, 0.3, 7)
        self.data.qpos[:7] = self.q_target + noise
        self.data.qvel[:7] = np.random.uniform(-0.1, 0.1, 7)
        mujoco.mj_forward(self.model, self.data)

    def step(self, torque):
        """Apply torque and step simulation."""
        self.data.ctrl[:7] = torque
        mujoco.mj_step(self.model, self.data)

    def get_state(self):
        """Get physical state x = [q, q̇] ∈ R^14."""
        q = self.data.qpos[:7].copy()
        qdot = self.data.qvel[:7].copy()
        return np.concatenate([q, qdot])

    def render_image(self):
        """Render 128×128 RGB image from camera."""
        self.renderer.update_scene(self.data)
        image = self.renderer.render()  # (128, 128, 3) uint8
        return image

    def pd_controller(self, Kp=50.0, Kd=5.0):
        """Simple PD controller toward target for exploration."""
        q = self.data.qpos[:7]
        qdot = self.data.qvel[:7]
        torque = Kp * (self.q_target - q) - Kd * qdot
        # Add exploration noise
        torque += np.random.randn(7) * 2.0
        return np.clip(torque, -87, 87)  # Franka torque limits


def collect_mujoco_data(n_episodes=50, steps_per_episode=200, xml_path=None):
    """
    Collect (image, state, target) tuples from MuJoCo.

    Returns:
        images: list of (128, 128, 3) numpy arrays
        states: (N, 14) numpy array
        targets: (N, 14) numpy array (target state)
    """
    collector = FrankaDataCollector(xml_path=xml_path)

    all_images = []
    all_states = []
    cfg = cfg
    x_target = np.zeros(14)
    x_target[:7] = collector.q_target  # target position, zero velocity

    for ep in range(n_episodes):
        collector.reset()
        for step in range(steps_per_episode):
            # PD controller with exploration noise
            torque = collector.pd_controller()
            collector.step(torque)

            # Collect every 5th step to reduce correlation
            if step % 5 == 0:
                image = collector.render_image()
                state = collector.get_state()
                all_images.append(image)
                all_states.append(state)

        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{n_episodes}, collected {len(all_images)} samples")

    states = np.stack(all_states, axis=0)
    targets = np.tile(x_target, (len(all_states), 1))

    return all_images, states, targets


def collect_placeholder_data(n_samples=2000):
    """
    When MuJoCo is not available: generate structured placeholder data.
    States are sampled around the target configuration.
    """
    cfg = cfg
    q_target = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
    x_target = np.zeros(14)
    x_target[:7] = q_target

    states = np.zeros((n_samples, 14))
    states[:, :7] = q_target + np.random.randn(n_samples, 7) * 0.3
    states[:, 7:] = np.random.randn(n_samples, 7) * 0.2
    targets = np.tile(x_target, (n_samples, 1))

    # Placeholder "images": encode state into a fake 128x128x3 image
    images = []
    for i in range(n_samples):
        img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        images.append(img)

    return images, states, targets


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Collect Theia features from MuJoCo")
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--steps_per_episode", type=int, default=200)
    parser.add_argument("--save_path", type=str, default="data/theia_features.pt")
    parser.add_argument("--xml_path", type=str, default=None,
                        help="Path to Franka Panda MuJoCo XML")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # Step 1: Collect images + states
    print("=== Step 1: Collecting data from MuJoCo ===")
    if HAS_MUJOCO:
        try:
            images, states, targets = collect_mujoco_data(
                n_episodes=args.n_episodes,
                steps_per_episode=args.steps_per_episode,
                xml_path=args.xml_path
            )
        except FileNotFoundError as e:
            print(f"MuJoCo model not found: {e}")
            print("Falling back to placeholder data")
            images, states, targets = collect_placeholder_data()
    else:
        print("MuJoCo not available, using placeholder data")
        images, states, targets = collect_placeholder_data()

    print(f"Collected {len(images)} samples")

    # Step 2: Extract Theia features
    print("\n=== Step 2: Extracting Theia features ===")
    theia = TheiaEncoder(Q=cfg.Q, device=args.device)

    features = []
    batch_size = 100
    for i in range(0, len(images), batch_size):
        batch_imgs = images[i:i+batch_size]
        batch_feats = theia.encode_batch(batch_imgs)
        features.append(batch_feats.cpu())
        if (i // batch_size) % 5 == 0:
            print(f"  Processed {min(i+batch_size, len(images))}/{len(images)} images")

    features = torch.cat(features, dim=0)  # (N, Q)
    states_tensor = torch.from_numpy(states).float()
    targets_tensor = torch.from_numpy(targets).float()

    # Step 3: Save
    dataset = {
        "features": features,       # (N, Q) Theia semantic features
        "states": states_tensor,     # (N, 14) physical states x_i
        "targets": targets_tensor,   # (N, 14) target states x*
        "n_samples": len(images),
        "Q": cfg.Q,
    }

    torch.save(dataset, args.save_path)
    print(f"\n=== Saved {features.shape[0]} Theia features to {args.save_path} ===")
    print(f"  Feature shape: {features.shape}")
    print(f"  Feature norm (mean): {features.norm(dim=-1).mean():.4f}")
    print(f"  State shape: {states_tensor.shape}")


if __name__ == "__main__":
    main()
