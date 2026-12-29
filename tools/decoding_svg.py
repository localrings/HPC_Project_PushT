"""Build the README chart using the scale and colors of docs/comparison.svg."""
import csv
from pathlib import Path


def main():
    with Path("results/decoding_ablation/summary.csv").open() as stream:
        rates = {r["mode"]: float(r["success"]) for r in csv.DictReader(stream)}
    labels = {"sampling": "Sampling", "argmax": "Argmax", "shuffle": "Trajectory Shuffle",
              "uniform": "Uniform", "average": "Average"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="307" viewBox="0 0 980 307">',
           '<title>HSP task success by contact decoding rule</title>',
           '<rect width="980" height="307" rx="18" fill="#102035"/>',
           '<g font-family="Arial, sans-serif" font-size="19" fill="#ecf4ff">',
           '<text x="30" y="40" font-weight="bold">Decoder</text>',
           '<text x="265" y="40" font-weight="bold">Task success</text>']
    for i, (mode, label) in enumerate(labels.items()):
        value = rates[mode]
        color = "#45dba4" if mode == "sampling" else "#74adff"
        y = 87 + 45*i
        svg.append(f'<text x="30" y="{y}">{label}</text>')
        svg.append(f'<rect x="265" y="{y-15}" rx="5" width="{value*570:.3f}" height="17" fill="{color}"/>')
        svg.append(f'<text x="945" y="{y}" text-anchor="end" fill="{color}">{value:.2%}</text>')
    Path("docs/decoding/success.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    main()
