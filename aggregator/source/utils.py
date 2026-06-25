from typing import List
from pathlib import Path


def load_inputs(feature_dir: Path, restrict_ids: List[str] = None):
    """
    Read from feature_dir
    """
    features_list = sorted([fp for fp in feature_dir.glob("*.pt")])
    print(f"{len(features_list)} features found under {feature_dir}")
    if restrict_ids is not None:
        features_list = [fp for fp in features_list if fp.stem in restrict_ids]
        print(f"Restricted input to {len(features_list)} cases based on the provided restrict list ({len(restrict_ids)})")
    return features_list
