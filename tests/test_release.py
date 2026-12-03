
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import compare
import evaluate
import prepare_data
import train
import verify


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def cli(self, module, args, **overrides):
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", [module.__name__, *map(str, args)]))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            for key, value in overrides.items():
                stack.enter_context(patch.object(module, key, value))
            result = module.main()
        return result, stdout.getvalue()

    def dataset(self, relative="input", absolute_yaml=False):
        folder = self.root / relative
        for split in ("train", "val", "test"):
            images = folder / "images" / split
            labels = folder / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (40, 32), (100, 80, 50)).save(images / f"{split}.jpg")
            (labels / f"{split}.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        config = {split: f"images/{split}" for split in ("train", "val", "test")}
        config["names"] = ["object"]
        if absolute_yaml:
            config["path"] = folder.as_posix()
        path = folder / "data.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path

    def test_colab_zip_keeps_a_completed_local_report(self):
        notebook = ROOT / "notebooks" / "n20_colab.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        export = next("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
                      and "files.download(str(archive))" in "".join(cell["source"]))
        archive = self.root / "n20_submission.zip"
        export = export.replace("/content/n20_submission.zip", archive.as_posix())
        runs = self.root / "runs"
        runs.mkdir()
        (runs / "TEST_LOG.txt").write_text("QA log\n", encoding="utf-8")
        (self.root / "REPORT.md").write_text("# Bản từ Colab\n", encoding="utf-8")
        learner = self.root / "learner"
        learner.mkdir()
        report = learner / "REPORT.md"
        report.write_text("# Báo cáo đã điền trên máy\n", encoding="utf-8")
        downloaded = []
        colab = SimpleNamespace(files=SimpleNamespace(download=downloaded.append))

        with self.chdir(), patch.dict(sys.modules, {"google.colab": colab}):
            for include_report in (False, True):
                with self.subTest(include_report=include_report):
                    code = export.replace("INCLUDE_COLAB_REPORT = False", f"INCLUDE_COLAB_REPORT = {include_report}")
                    exec(compile(code, "Colab export cell", "exec"), {"Path": Path, "RUNS": Path("runs")})
                    with ZipFile(archive) as output:
                        expected = {"runs/TEST_LOG.txt"}
                        if include_report:
                            expected.add("REPORT-colab.md")
                            self.assertEqual(output.read("REPORT-colab.md"), (self.root / "REPORT.md").read_bytes())
                        self.assertEqual(set(output.namelist()), expected)
                        output.extractall(learner)
                    self.assertEqual(report.read_text(encoding="utf-8"), "# Báo cáo đã điền trên máy\n")
        self.assertEqual(downloaded, [str(archive), str(archive)])

    def test_prepare_relative_yaml_without_path(self):
        y = self.dataset()
        with self.chdir():
            self.cli(prepare_data, ["--source", y.relative_to(self.root), "--name", "prepared", "--keep-splits"], LAB=self.root)
        self.assertEqual(len(list((self.root / "data" / "prepared").rglob("*.jpg"))), 3)

    @contextlib.contextmanager
    def chdir(self):
        import os
        cwd = Path.cwd()
        os.chdir(self.root)
        try:
            yield
        finally:
            os.chdir(cwd)

    def test_prepare_refuses_to_erase_input_or_existing_target(self):
        y = self.dataset("data/keep", absolute_yaml=True)
        image = y.parent / "images/train/train.jpg"
        with self.assertRaises(SystemExit):
            self.cli(prepare_data, ["--source", y, "--name", "keep", "--keep-splits"], LAB=self.root)
        self.assertTrue(y.is_file())
        self.assertTrue(image.is_file())

    def detector_metrics(self):
        box = SimpleNamespace(
            p_curve=np.array([np.ones(1000), np.zeros(1000)]),
            r_curve=np.array([np.ones(1000), np.zeros(1000)]),
            px=np.linspace(0.0, 1.0, 1000),
            map=0.5, map50=0.5, mp=0.6, mr=0.7,
        )
        return SimpleNamespace(box=box)

    def test_calibration_keeps_the_zero_recall_class(self):
        day = evaluate.metrics_dict(self.detector_metrics())
        self.assertEqual(day["n_classes_seen"], 2)
        self.assertEqual(day["curves"]["recall"][5], 0.5)

    def test_final_test_requires_threshold_and_records_the_fixed_point(self):
        y = self.dataset(absolute_yaml=True)
        run = self.root / "runs" / "best_s0"
        checkpoint = run / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        model = SimpleNamespace(ckpt={}, val=lambda **kwargs: self.detector_metrics())
        args = [run, "--data", y, "--split", "test", "--final"]
        with patch("ultralytics.YOLO", return_value=model):
            with self.assertRaises(SystemExit):
                self.cli(evaluate, args, RUNS=run.parent, env_info=lambda: {}, default_device=lambda: "cpu")
            self.assertFalse((run.parent / "TEST_LOG.txt").exists())
            (run / "threshold.json").write_text(json.dumps({"chosen": {"conf": 0.25}}), encoding="utf-8")
            self.cli(evaluate, args, RUNS=run.parent, env_info=lambda: {}, default_device=lambda: "cpu")
        result = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
        self.assertEqual(result["threshold"], 0.25)
        self.assertEqual(result["run"], run.name)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(len((run.parent / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines()), 1)

    def test_prepare_raw_yolo_requires_class_names_before_writing(self):
        source = self.root / "raw YOLO"
        images = source / "images"
        images.mkdir(parents=True)
        for index in range(5):
            Image.new("RGB", (32, 32)).save(images / f"{index}.jpg")
        with self.assertRaisesRegex(SystemExit, "classes.txt"):
            self.cli(prepare_data, ["--source", source, "--name", "prepared"], LAB=self.root)
        self.assertFalse((self.root / "data" / "prepared").exists())

        (source / "classes.txt").write_text("object\nsecond\n", encoding="utf-8")
        self.cli(prepare_data, ["--source", source, "--name", "prepared"], LAB=self.root)
        config = yaml.safe_load((self.root / "data" / "prepared" / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["names"], {0: "object", 1: "second"})

    def test_kept_splits_reject_a_shared_video_group(self):
        y = self.dataset()
        for i, split in enumerate(("train", "val", "test")):
            image = y.parent / "images" / split / f"{split}.jpg"
            image.rename(image.with_name(f"scene_f{i}.jpg"))
        with self.assertRaises(SystemExit):
            self.cli(prepare_data, ["--source", y, "--keep-splits", "--group", r"^(.+?)_f\d+$"], LAB=self.root)
        self.assertFalse((self.root / "data").exists())

    def test_train_reuse_requires_same_arguments_and_dataset_contents(self):
        y = self.dataset()
        runs = self.root / "runs"
        run = runs / "base_s0"
        calls = []

        def fit(**kwargs):
            checkpoint = run / "weights" / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (run / "results.csv").write_text("epoch,loss\n1,0.4\n", encoding="utf-8")
            calls.append(kwargs)

        args = ["--name", "base_s0", "--reuse", f"data={y}", "epochs=3"]
        model = SimpleNamespace(train=fit)
        with patch("ultralytics.YOLO", return_value=model):
            overrides = {"RUNS": runs, "default_device": lambda: "cpu", "env_info": lambda: {}}
            self.cli(train, args, **overrides)
            self.cli(train, args, **overrides)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(SystemExit):
                self.cli(train, [*args[:-1], "epochs=12"], **overrides)
            label = y.parent / "labels/train/train.txt"
            original_label = label.read_bytes()
            label.write_bytes(original_label.replace(b"0.25", b"0.35", 1))
            with self.assertRaises(SystemExit):
                self.cli(train, args, **overrides)
            label.write_bytes(original_label)
            self.assertIn("Dùng lại", self.cli(train, args, **overrides)[1])

            image = y.parent / "images/val/val.jpg"
            original_image = image.read_bytes()
            Image.new("RGB", (40, 32), (210, 30, 20)).save(image)
            with self.assertRaises(SystemExit):
                self.cli(train, args, **overrides)
            image.write_bytes(original_image)
            self.assertIn("Dùng lại", self.cli(train, args, **overrides)[1])

            y.write_text(y.read_text(encoding="utf-8") + "# updated manifest\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.cli(train, args, **overrides)
        self.assertEqual(len(calls), 1)

    def test_final_reuse_refuses_a_changed_threshold_and_never_repeats_test(self):
        y = self.dataset(absolute_yaml=True)
        run = self.root / "runs" / "best_s0"
        checkpoint = run / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        calls = []
        def validate(**kwargs):
            calls.append(kwargs)
            return self.detector_metrics()
        args = [run, "--data", y, "--split", "test", "--final", "--reuse"]
        overrides = {"RUNS": run.parent, "env_info": lambda: {}, "default_device": lambda: "cpu"}
        model = SimpleNamespace(ckpt={}, val=validate)
        threshold = run / "threshold.json"
        def choose(value):
            threshold.write_text(json.dumps({"chosen": {"conf": value}}), encoding="utf-8")
        choose(0.25)
        with patch("ultralytics.YOLO", return_value=model):
            self.cli(evaluate, args, **overrides)
            self.cli(evaluate, args, **overrides)
            choose(0.5)
            with self.assertRaises(SystemExit):
                self.cli(evaluate, args, **overrides)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len((run.parent / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines()), 1)
        self.assertEqual(json.loads((run / "eval_test.json").read_text(encoding="utf-8"))["threshold"], 0.25)

    def test_preview_plots_validation(self):
        y = self.dataset(absolute_yaml=True)
        run = self.root / "runs" / "base_s0"
        checkpoint = run / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        calls = []
        def validate(**kwargs):
            calls.append(kwargs)
            return self.detector_metrics()
        model = SimpleNamespace(ckpt={}, val=validate)
        with patch("ultralytics.YOLO", return_value=model):
            self.cli(evaluate, [run, "--data", y, "--preview"], RUNS=run.parent,
                     env_info=lambda: {}, default_device=lambda: "cpu")
        self.assertEqual([call["plots"] for call in calls], [True])
        self.assertEqual(calls[0]["name"], "base_s0_val")

    def test_val_reuse_refuses_image_and_label_edits_at_the_same_path(self):
        day = self.dataset(absolute_yaml=True)
        run = self.root / "runs" / "base_s0"
        checkpoint = run / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        model = SimpleNamespace(ckpt={}, val=lambda **kwargs: self.detector_metrics())
        args = [run, "--data", day, "--reuse"]
        overrides = {"RUNS": run.parent, "env_info": lambda: {}, "default_device": lambda: "cpu"}
        output = run / "eval_val.json"
        with patch("ultralytics.YOLO", return_value=model):
            self.cli(evaluate, args, **overrides)
            original = output.read_bytes()
            self.assertIn("Dùng lại", self.cli(evaluate, args, **overrides)[1])
            image = day.parent / "images/val/val.jpg"
            old_image = image.read_bytes()
            Image.new("RGB", (40, 32), (180, 30, 20)).save(image)
            with self.assertRaises(SystemExit):
                self.cli(evaluate, args, **overrides)
            image.write_bytes(old_image)
            self.assertIn("Dùng lại", self.cli(evaluate, args, **overrides)[1])

            label = day.parent / "labels/val/val.txt"
            before = label.read_text(encoding="utf-8")
            label.write_text(before.replace("0.25", "0.50"), encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.cli(evaluate, args, **overrides)
        self.assertEqual(output.read_bytes(), original)

    def test_metric_comparisons_keep_separate_evidence(self):
        runs = self.root / "runs"
        for prefix, val in (("base", 0.4), ("mix", 0.5)):
            for seed in range(2):
                run = runs / f"{prefix}_s{seed}"
                run.mkdir(parents=True)
                (run / "eval_val.json").write_text(json.dumps({
                    "map50_95": val, "recall": val - 0.1
                }), encoding="utf-8")
        args = ["--a", runs / "base_s*", "--b", runs / "mix_s*"]
        for metric in ("map50_95", "recall"):
            self.cli(compare, [*args, "--metric", metric], RUNS=runs)
        found = [json.loads(path.read_text(encoding="utf-8"))["metric"] for path in runs.glob("compare*.json")]
        self.assertCountEqual(found, ["map50_95", "recall"])
        for path in runs.glob("compare*.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNone(result["ci95"])
            self.assertEqual(result["min_max"], [0.1, 0.1])
        (runs / "mix_s1" / "eval_val.json").unlink()
        with self.assertRaises(SystemExit):
            self.cli(compare, args, RUNS=runs)

    def report(self, run_names, comparison="Baseline: base\nCấu hình chốt: mix"):
        intro = "Nội dung dùng để kiểm hồ sơ với các giá trị 0.4 và 0.5 trên hai lượt đo."
        headings = ["Bài toán", "Baseline", "Chẩn đoán", "Thí nghiệm", "So sánh", "Ngưỡng", "Test", "Hạn chế", "Cách chạy"]
        body = ["# QA fixture"]
        for title in headings:
            body.append(f"## {title}\n{intro}")
            if title == "Thí nghiệm":
                body.append("| Run | Thay đổi | Metric chính | Metric phụ |\n|---|---|---|---|\n" +
                            "\n".join(f"| {name} | qa | 0.5 | 0.4 |" for name in run_names))
            if title == "So sánh":
                body.append(comparison)
        (self.root / "REPORT.md").write_text("\n\n".join(body) + "\n", encoding="utf-8")

    def test_checker_rejects_unpaired_seeds_and_missing_logs(self):
        names = ["base_s0", "base_s1", "mix_s2", "mix_s3"]
        self.report(names)
        for name in names:
            run = self.root / "runs" / name
            run.mkdir(parents=True)
            (run / "dummy.log").write_text("fixture", encoding="utf-8")
        result, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(result, 1, output)

    def complete_submission(self):
        names = ["base_s0", "base_s1", "mix_s0", "mix_s1", "hsv_s0", "wsd_s0"]
        self.report(names)
        for name in names:
            run = self.root / "runs" / name
            run.mkdir(parents=True)
            (run / "results.csv").write_text("epoch,loss\n1,0.4\n", encoding="utf-8")
            (run / "eval_val.json").write_text('{"acc":0.5,"recall":0.4}', encoding="utf-8")
        (self.root / "runs/mix_s0/eval_test.json").write_text('{"acc":0.5,"recall":0.4}', encoding="utf-8")
        (self.root / "runs/TEST_LOG.txt").write_text("2026-12-03 12:00:00  mix_s0\n", encoding="utf-8")
        report = self.root / "REPORT.md"
        report.write_text(report.read_text(encoding="utf-8").replace("## Test\n", "## Test\n1 lần trên mix_s0.\n"), encoding="utf-8")
        self.assertEqual(self.cli(verify, [], ROOT=self.root)[0], 0)

    def test_checker_accepts_a_complete_paired_submission(self):
        self.complete_submission()
        self.assertEqual(self.cli(verify, [], ROOT=self.root)[0], 0)

    def test_checker_matches_test_log_and_threshold_to_the_final_run(self):
        self.complete_submission()
        runs = self.root / "runs"
        log = runs / "TEST_LOG.txt"
        final = runs / "mix_s0"
        result = final / "eval_test.json"
        scores = json.loads(result.read_text(encoding="utf-8"))
        result.write_text(json.dumps(dict(scores, threshold=0.27)), encoding="utf-8")
        (final / "threshold.json").write_text(
            '{"chosen":{"conf":0.5}}', encoding="utf-8")
        log.write_text("2026-12-03 12:00:00  runs/base_s0/weights/best.pt  threshold=0.27\n", encoding="utf-8")
        status, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(status, 1)
        self.assertIn("mix_s0", output)
        log.write_text("2026-12-03 12:00:00  runs/mix_s0/weights/best.pt  threshold=0.27\n", encoding="utf-8")
        status, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(status, 1)
        self.assertIn("ngưỡng", output)
        result.write_text(json.dumps(dict(scores, threshold=0.5)), encoding="utf-8")
        log.write_text("2026-12-03 12:00:00\tmix_s0\tthreshold=0.5\n", encoding="utf-8")
        self.assertEqual(self.cli(verify, [], ROOT=self.root)[0], 0)

    def test_valid_test_result_does_not_hide_other_invalid_test_files(self):
        self.complete_submission()
        runs = self.root / "runs"
        copied = runs / "mix_s1" / "eval_test.json"
        copied.write_text('{"run":"base_s1","acc":0.7}', encoding="utf-8")
        status, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(status, 1, output)
        self.assertIn("mix_s1", output)

        copied.unlink()
        extra = runs / "old_s2"
        extra.mkdir()
        (extra / "eval_test.json").write_text("{}", encoding="utf-8")
        status, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(status, 1, output)
        self.assertIn("old_s2", output)

    def test_checker_rejects_copied_test_result_with_another_run(self):
        self.complete_submission()
        result = self.root / "runs/mix_s0/eval_test.json"
        scores = json.loads(result.read_text(encoding="utf-8"))
        for identifier in (
            {"run": "base_s0"},
            {"weights": r"C:\\lab\\runs\\base_s0\\weights\\best.pt"},
            {"run": "mix_s0", "weights": "runs/base_s0/weights/best.pt"},
        ):
            with self.subTest(identifier=identifier):
                result.write_text(json.dumps(dict(scores, **identifier)), encoding="utf-8")
                status, output = self.cli(verify, [], ROOT=self.root)
                self.assertEqual(status, 1)
                self.assertIn("base_s0", output)
        result.write_text(json.dumps(dict(scores, run="mix_s0", weights="runs/mix_s0/weights/best.pt")),
                          encoding="utf-8")
        self.assertEqual(self.cli(verify, [], ROOT=self.root)[0], 0)
