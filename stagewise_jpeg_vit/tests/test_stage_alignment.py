"""Every stage must see the same augmented coefficients. Usage: python tests/test_stage_alignment.py --image <512x512 JPEG>"""
import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import datasets as ds
from models.plainvit import ViT
from utils.configs import generate_config
from utils.custom_transforms import DCDiffQuantDCT

BYTE_STAGE = "raw_byte"
SEEDS = range(8)


def coefficients(image, stage, split, seed):
    aug = generate_config(stage=stage).TRAIN.AUGLIST
    torch.manual_seed(seed)
    _, quant, y, cbcr = ds.load_augmented_mcu_coefficients(
        image, type=split, stage=stage, ops_list=aug, num_ops=2, ops_magnitude=3,
    )
    return quant, y, cbcr


def test_coefficients(image):
    for split in ("train", "val"):
        for seed in SEEDS:
            quant, y, cbcr = coefficients(image, "quant_dct", split, seed)
            _, y_raw, cbcr_raw = coefficients(image, BYTE_STAGE, split, seed)
            assert torch.equal(y, y_raw) and torch.equal(cbcr, cbcr_raw), (split, seed)
            _, y_dpcm, cbcr_dpcm = coefficients(image, "dc_diff_ac", split, seed)
            y_ref, cbcr_ref = DCDiffQuantDCT(mode="standard")((y, cbcr))
            assert torch.equal(y_dpcm, y_ref) and torch.equal(cbcr_dpcm, cbcr_ref), (split, seed)
    print("OK raw_byte and dc_diff_ac use the quant_dct coefficients")


def test_dataset_items(image, workdir):
    index = Path(workdir) / "index.csv"
    index.write_text(f"Filepath,Label\n{image},0\n")
    aug = generate_config(stage=BYTE_STAGE).TRAIN.AUGLIST
    for split in ("train", "val"):
        items = {}
        for stage in (BYTE_STAGE, "rlc_dcac_2d_direct"):
            dataset = ds.imagenet_dataset_indexing(
                indexfile=str(index), type=split, stage=stage, rlc_lmax=2048,
                ops_list=aug, num_ops=2, ops_magnitude=3,
            )
            for seed in SEEDS:
                torch.manual_seed(seed)
                items[stage, seed] = dataset[0][0]
        for seed in SEEDS:
            quant, y, cbcr = coefficients(image, "quant_dct", split, seed)
            buffer = ds.dm.write_coefficients_to_buffer(ds.MCU_OUTPUT_DIM, quant, y, cbcr)
            payload, mask = ds.pack_mcu_structured_tensors(
                ds.bm.read_mcu_packed_bytes_from_buffer(buffer)["mcus"], lmax=2048)[:2]
            assert torch.equal(items[BYTE_STAGE, seed][0], payload) and torch.equal(items[BYTE_STAGE, seed][1], mask)
            run, value, event_mask, _ = ds.pack_rlc_event_tensors_2d(
                ds.bm.read_syntax_patches_from_buffer(buffer)["mcus"], lmax=2048)
            for got, want in zip(items["rlc_dcac_2d_direct", seed], (run, value, event_mask)):
                assert torch.allclose(got.float(), want.float())
    print("OK raw bytes and events come from the same scan")


def test_conv_width():
    for stage, name in ((BYTE_STAGE, "byte_embed"), ("huff_dcac_2d_cp_concat_conv_direct", "symbol_embed")):
        model = ViT(emb_size=384, depth=1, n_classes=10, stage=stage, ver=3, numeric_feature_dim=128)
        assert getattr(model.patchembed, name).weight.shape[1] == 128, stage
    print("OK conv embedding width")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    test_coefficients(args.image)
    with tempfile.TemporaryDirectory() as workdir:
        test_dataset_items(args.image, workdir)
    test_conv_width()
