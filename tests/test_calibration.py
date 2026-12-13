import json
import sys

import pytest

from costmodel import calibrated


def test_device_inputs_and_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mb = tmp_path / "results/microbench"
    run = mb / "gpu-20260101_120000"
    run.mkdir(parents=True)
    (mb / "gpu-other-20260101_130000").mkdir()
    (run / "batched_f16.txt").write_text("|2048|0|8|0|0|0|0|441|0|0|\n")
    (run / "prefill_f16.json").write_text('[{"n_prompt": 256, "avg_ts": 4000}]')
    (mb / "slot_offload_gpu-shm_20260101_120000.csv").write_text(
        "n_tokens,file_bytes,save_ms,restore_ms,reprefill_ms\n"
        "1024,58720256,50,25,200\n2048,117440512,100,50,410\n4096,234881024,200,100,850\n"
    )
    monkeypatch.setattr(sys, "argv", ["calibrated", "--tag", "gpu", "--gpu-mib", "8192",
                                      "--server-fixed-mib", "4608"])
    calibrated.main()
    data = json.loads((tmp_path / "results/calibration/calibrated_gpu.json").read_text())
    assert data["kv_budget_tokens_max"] == 3072 * 1024**2 // 57344
    assert data["decode_tok_s_by_batch"] == {"8": 441}
    assert not (tmp_path / "costmodel").exists()


def test_custom_device_requires_memory_settings(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["calibrated", "--tag", "gpu"])
    with pytest.raises(SystemExit):
        calibrated.main()
    assert "--gpu-mib" in capsys.readouterr().err
