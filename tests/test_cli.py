"""CLI smoke test on a short synthetic sample."""

from __future__ import annotations

from index_enhancement.cli import main


def test_cli_all_strategies(tmp_path, capsys) -> None:
    output = tmp_path / "summary.csv"
    code = main(
        [
            "--strategy",
            "all",
            "--seed",
            "1",
            "--months",
            "36",
            "--n-csi300",
            "16",
            "--n-csi1000",
            "18",
            "--cost-bps",
            "10",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "沪深300指数增强" in text
    assert "中证1000指数增强" in text
    assert "行业中性残差动量增强" in text
    assert "不构成投资建议" in text
    assert "信息比率" in text
    assert "行业主动" in text
    saved = output.read_text(encoding="utf-8-sig")
    assert "csi300" in saved
    assert "csi1000" in saved
    assert "residual" in saved


def test_cli_rejects_a_short_sample(capsys) -> None:
    code = None
    try:
        code = main(["--strategy", "csi300", "--months", "6", "--n-csi300", "12", "--n-csi1000", "12"])
    except SystemExit as exc:
        code = int(exc.code)
    assert code != 0
