import csv
import json
import shutil
from pathlib import Path

runs = Path("runs")
out = Path("report_assets")
out.mkdir(exist_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def percent(value):
    return f"{100 * float(value):.2f}"


def mse(value):
    return f"{float(value):.6f}"


def write_macros(macros):
    text = "\n".join(
        rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()
    )
    (out / "numbers.tex").write_text(text + "\n", encoding="utf-8")


def write_rows(filename, rows):
    text = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    (out / filename).write_text(text + "\n", encoding="utf-8")


def require(path):
    if not path.is_file():
        raise SystemExit(f"Missing report input: {path}")


q1 = runs / "comparison"
memory = runs / "memorisation"
q2 = runs / "q2"
q3 = runs / "q3"

for path in (
    q1 / "test_results.json", q1 / "comparison.png",
    memory / "timeline.json", memory / "memorisation.png",
    q2 / "test_results.csv", q2 / "class_errors.csv",
    q3 / "validation_summary.csv", q3 / "selection.json",
    q3 / "representation_test.csv", q3 / "denoising_test.csv",
):
    require(path)

q1_results = read_json(q1 / "test_results.json")
q1_names = (("mlp", "Flat MLP"), ("cnn", "Intact CNN"),
            ("shuffled_cnn", "Pixel-shuffled CNN"))
write_rows("qone.tex", [
    (label, f"{q1_results[key]['parameters']:,}",
     q1_results[key]["best_epoch"],
     percent(q1_results[key]["best_val_accuracy"]),
     percent(q1_results[key]["test_accuracy"]))
    for key, label in q1_names
])

timeline = read_json(memory / "timeline.json")
events = (
    ("initial", "Initial"),
    ("validation_crossing", "Validation crossing"),
    ("random_target_crossing", "Random-label crossing"),
    ("peak_validation", "Peak validation"),
    ("final", "Final"),
)
memory_rows = []
for key, label in events:
    row = timeline[key]
    if row is None:
        memory_rows.append((label, "--", "--", "--", "--"))
    else:
        memory_rows.append((
            label, int(row["epoch"]), percent(row["train_clean"]),
            percent(row["val_accuracy"]), percent(row["train_random"]),
        ))
write_rows("memory.tex", memory_rows)

def crossing_text(row):
    if row is None:
        return "--"
    return str(int(row["epoch"]))


q2_results = {
    (row["condition"], row["model"]): row
    for row in read_csv(q2 / "test_results.csv")
}
conditions = (("clean", "Clean"), ("pixel", "Pixel"), ("block", "Block"))
q2_rows = []
for condition, label in conditions:
    for model in ("mlp", "cnn"):
        row = q2_results[condition, model]
        q2_rows.append((
            label, model.upper(), f"{int(row['parameters']):,}",
            percent(row["test_accuracy"]),
            percent(row["mean_confidence_wrong"]),
        ))
write_rows("qtwo.tex", q2_rows)

class_rows = {
    (row["condition"], row["class"]): row
    for row in read_csv(q2 / "class_errors.csv")
    if row["model"] == "cnn" and row["mean_confidence_wrong"]
}
# Use a pre-specified class for the example in the report.
example_class = "cat"
write_rows("qtwoclass.tex", [
    (label, percent(class_rows[condition, example_class]["error_rate"]),
     percent(class_rows[condition, example_class]["mean_confidence_wrong"]))
    for condition, label in conditions
])

validation = {
    int(row["bottleneck"]): row
    for row in read_csv(q3 / "validation_summary.csv")
    if row["model"].startswith("clean_")
}
representation = {
    int(row["bottleneck"]): row
    for row in read_csv(q3 / "representation_test.csv")
}
selection = read_json(q3 / "selection.json")
width = int(selection["bottleneck"])
write_rows("qthree.tex", [
    (size, f"{int(validation[size]['parameters']):,}",
     mse(validation[size]["best_val_mse"]),
     mse(representation[size]["clean_test_mse"]),
     percent(representation[size]["linear_probe_test_accuracy"]))
    for size in sorted(validation)
])

denoising = {
    row["input"]: row for row in read_csv(q3 / "denoising_test.csv")
}
variants = (
    ("clean", "Clean image"),
    ("noisy", "Noisy image"),
    ("clean_ae_on_noisy", "Clean AE on noisy image"),
    ("denoiser_on_noisy", "Denoising AE on noisy image"),
)
write_rows("denoising.tex", [
    (label, percent(denoising[key]["test_accuracy"]),
     mse(denoising[key]["test_pixel_mse_to_clean"]))
    for key, label in variants
])

macros = {
    "QOneSpatialGap": percent(
        q1_results["cnn"]["test_accuracy"]
        - q1_results["shuffled_cnn"]["test_accuracy"]
    ),
    "MemoryValEpoch": crossing_text(timeline["validation_crossing"]),
    "MemoryRandomEpoch": crossing_text(timeline["random_target_crossing"]),
    "MemoryFinalRandom": percent(timeline["final"]["train_random"]),
    "MemoryFinalVal": percent(timeline["final"]["val_accuracy"]),
    "SelectedWidth": str(width),
    "SelectedValMSE": mse(selection["best_val_mse"]),
    "SelectedTestMSE": mse(representation[width]["clean_test_mse"]),
}
for condition, macro in (
    ("clean", "CleanGap"), ("pixel", "PixelGap"), ("block", "BlockGap")
):
    macros[macro] = percent(
        float(q2_results[condition, "cnn"]["test_accuracy"])
        - float(q2_results[condition, "mlp"]["test_accuracy"])
    )
write_macros(macros)

shutil.copyfile(q1 / "comparison.png", out / "comparison.png")
shutil.copyfile(memory / "memorisation.png", out / "memorisation.png")
print(f"Upload the complete {out} folder to Overleaf.")