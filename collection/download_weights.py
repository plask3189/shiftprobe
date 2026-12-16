"""Download selected network weight files for selected DR.Q runs.

The HuggingFace repo (dmux/DR.Q) is ~535 GB. This script never snapshots it:
it lists the files of one run folder at a time through the API and fetches
only the named files from each folder. By default these are encoder.pt and
policy.pt. Only the network weight files in ALLOWED can be requested; no
.npy / .npz file and no optimizer state is ever downloaded.

Usage:
    python download_weights.py --tasks Gym-Walker2d-v4 --seeds 0
    # Phase 4 (approved 2026-11-06): the three target networks
    python download_weights.py --tasks Gym-Walker2d-v4 --seeds 0 \
        --files encoder_target.pt policy_target.pt value_target.pt
"""
import argparse
import json
import os

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = 'dmux/DR.Q'
REVISION = 'd31f529b9eef3999f353498a9cb66c35eb8021b2'  # repo sha on 2026-11-05
WANTED = ('encoder.pt', 'policy.pt')
# Plain state dicts, loaded with torch.load(weights_only=True). Nothing else may be fetched.
ALLOWED = ('encoder.pt', 'policy.pt', 'value.pt', 'encoder_target.pt', 'policy_target.pt', 'value_target.pt')
# Adaptation study (approved 2026-11-07): optimizer states (state dicts, weights_only), the replay buffer
# (buffer_data.npz, loaded with allow_pickle=False), and the two small pickled .npy files, which are only
# disassembled with pickletools, never unpickled.
ALLOWED += ('encoder_optimizer.pt', 'policy_optimizer.pt', 'value_optimizer.pt', 'buffer_data.npz',
            'buffer_var.npy', 'agent_var.npy')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--weights_dir', default='weights')
    parser.add_argument('--files', nargs='+', default=list(WANTED), choices=ALLOWED,
                        help='Weight files to fetch from each run folder.')
    args = parser.parse_args()

    api = HfApi()
    manifest_path = os.path.join(args.weights_dir, 'manifest.json')
    os.makedirs(args.weights_dir, exist_ok=True)
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}

    for task in args.tasks:
        for seed in args.seeds:
            folder = f'DRQ+{task}+{seed}'
            listing = {
                f.path: f.size
                for f in api.list_repo_tree(REPO_ID, path_in_repo=folder, revision=REVISION)
            }
            for name in args.files:
                path = f'{folder}/{name}'
                if path not in listing:
                    raise SystemExit(f'MISSING on HuggingFace: {path}. Files there: {sorted(listing)}')
                local = hf_hub_download(REPO_ID, path, revision=REVISION, local_dir=args.weights_dir)
                size = os.path.getsize(local)
                if size != listing[path]:
                    raise SystemExit(f'Size mismatch for {path}: local {size}, remote {listing[path]}')
                manifest[path] = size
                print(f'{path}\t{size} bytes')

    json.dump(manifest, open(manifest_path, 'w'), indent=1, sort_keys=True)
    total = sum(manifest.values())
    print(f'Total downloaded so far: {len(manifest)} files, {total} bytes ({total / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
