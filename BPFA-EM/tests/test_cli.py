import numpy as np
import pytest

from bpfa_em.cli import main
from test_h5oina import make_h5oina


def test_cli_top_level_help(capsys):
    # Regression: a bare '%' in a subparser help string crashed
    # argparse help formatting with ValueError.
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    text = capsys.readouterr().out
    assert "sparse-compare" in text
    assert "30%" in text


def test_cli_info_and_reconstruct_image(tmp_path, capsys):
    yy, xx = np.mgrid[0:32, 0:32]
    img = (120 + 40 * np.sin(xx / 4.0) * np.cos(yy / 5.0)).astype(np.float32)
    p = tmp_path / "img.npy"
    np.save(p, img)
    assert main(["info", str(p)]) == 0
    out = tmp_path / "rec.npz"
    rc = main([
        "reconstruct", str(p), "--output", str(out), "--mask-frac", "0.3",
        "--patch-size", "6", "--K", "32", "--epochs", "1",
        "--batch-size", "128", "--seed", "0",
    ])
    assert rc == 0
    text = capsys.readouterr().out
    assert "PSNR" in text
    with np.load(out) as z:
        rec = z["data"]
    assert rec.shape == img.shape
    assert np.all(np.isfinite(rec))


def test_cli_extract_h5oina(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    out = tmp_path / "cube.npz"
    assert main(["extract", str(p), "--elements", "Si", "--output", str(out)]) == 0
    with np.load(out) as z:
        assert z["data"].shape[:2] == (10, 12)
        assert "energies_kev" in z
