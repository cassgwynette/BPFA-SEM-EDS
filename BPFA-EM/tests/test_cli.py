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


def test_cli_image_crop_applies(tmp_path):
    # --crop applies to plain images too (reconstruct and extract),
    # matching sparse-compare, instead of being silently ignored.
    img = (np.arange(32 * 32) % 251).astype(np.float32).reshape(32, 32)
    p = tmp_path / "img.npy"
    np.save(p, img)

    out = tmp_path / "rec.npy"
    assert main([
        "reconstruct", str(p), "--output", str(out), "--crop", "16",
        "--patch-size", "4", "--K", "8", "--epochs", "1",
        "--batch-size", "32", "--seed", "0",
    ]) == 0
    assert np.load(out).shape == (16, 16)

    out2 = tmp_path / "ext.npy"
    assert main(["extract", str(p), "--output", str(out2), "--crop", "8"]) == 0
    np.testing.assert_array_equal(np.load(out2), img[:8, :8])

    out3 = tmp_path / "ext3.npy"
    assert main([
        "extract", str(p), "--output", str(out3), "--crop", "2,10,3,11",
    ]) == 0
    np.testing.assert_array_equal(np.load(out3), img[2:10, 3:11])


def test_cli_image_eds_flags_rejected(tmp_path):
    # --elements/--channels/--half-width on image input are parser
    # errors in every subcommand, never silently ignored.
    p = tmp_path / "img.npy"
    np.save(p, np.zeros((16, 16), dtype=np.float32))
    out = tmp_path / "out.npy"
    bad_argv = [
        ["reconstruct", str(p), "--output", str(out), "--elements", "Si"],
        ["reconstruct", str(p), "--output", str(out), "--channels", "1"],
        ["reconstruct", str(p), "--output", str(out), "--half-width", "0.1"],
        ["extract", str(p), "--output", str(out), "--elements", "Si"],
        ["extract", str(p), "--output", str(out), "--channels", "1"],
        ["extract", str(p), "--output", str(out), "--half-width", "0.1"],
        ["sparse-compare", str(p), "--half-width", "0.1",
         "--output", str(tmp_path / "fig.png")],
    ]
    for argv in bad_argv:
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2, argv


def test_cli_parameter_validation_is_parser_error(tmp_path):
    # Invalid reconstruct/sparse-compare parameters exit with a
    # parser error (code 2) before loading/training, not tracebacks.
    p = tmp_path / "img.npy"
    np.save(p, np.zeros((24, 24), dtype=np.float32))
    out = tmp_path / "out.npy"
    rec = ["reconstruct", str(p), "--output", str(out)]
    bad_argv = [
        rec + ["--epochs", "0"],
        rec + ["--K", "0"],
        rec + ["--batch-size", "0"],
        rec + ["--patch-size", "0"],
        rec + ["--step", "0"],
        rec + ["--step", "8", "--patch-size", "4"],
        rec + ["--sigma", "-1"],
        rec + ["--sigma", "0"],
        rec + ["--seed", "-1"],
        rec + ["--mask-frac", "0"],
        rec + ["--mask-frac", "1.5"],
        ["sparse-compare", str(p), "--fractions", "0.1", "--K", "8",
         "--max-atoms", "100", "--output", str(tmp_path / "f.png")],
        ["sparse-compare", str(p), "--fractions", "0.1",
         "--patch-size", "4", "--step", "8",
         "--output", str(tmp_path / "f.png")],
    ]
    for argv in bad_argv:
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2, argv


def test_cli_reconstruct_npy_warns_extra_not_saved(tmp_path, capsys):
    # dictionary/pi_mean metadata only fits in .npz; saving to .npy
    # must warn instead of dropping them silently.
    p = tmp_path / "img.npy"
    np.save(p, np.zeros((24, 24), dtype=np.float32) + 100)
    out = tmp_path / "rec.npy"
    assert main([
        "reconstruct", str(p), "--output", str(out), "--mask-frac", "0.3",
        "--patch-size", "4", "--K", "8", "--epochs", "1",
        "--batch-size", "32", "--seed", "0",
    ]) == 0
    err = capsys.readouterr().err
    assert "not saved" in err and "dictionary" in err
    assert np.load(out).shape == (24, 24)


def test_cli_reconstruct_patch_larger_than_image_is_parser_error(tmp_path):
    # A patch bigger than the image is a parser error (exit 2),
    # not a PatchGrid traceback.
    p = tmp_path / "img.npy"
    np.save(p, np.zeros((16, 16), dtype=np.float32))
    with pytest.raises(SystemExit) as excinfo:
        main(["reconstruct", str(p), "--output", str(tmp_path / "o.npy"),
              "--patch-size", "32"])
    assert excinfo.value.code == 2


def test_cli_sparse_compare_slice_and_page_rejected_on_wrong_input(tmp_path):
    p = tmp_path / "img.npy"
    np.save(p, np.zeros((16, 16), dtype=np.float32) + 100)
    with pytest.raises(SystemExit) as excinfo:
        main(["sparse-compare", str(p), "--slice", "2",
              "--output", str(tmp_path / "f.png")])
    assert excinfo.value.code == 2

    hp = tmp_path / "m.h5oina"
    make_h5oina(hp)
    with pytest.raises(SystemExit) as excinfo:
        main(["sparse-compare", str(hp), "--page", "1", "--elements", "Si",
              "--output", str(tmp_path / "f2.png")])
    assert excinfo.value.code == 2


def test_cli_extract_h5oina(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    out = tmp_path / "cube.npz"
    assert main(["extract", str(p), "--elements", "Si", "--output", str(out)]) == 0
    with np.load(out) as z:
        assert z["data"].shape[:2] == (10, 12)
        assert "energies_kev" in z
