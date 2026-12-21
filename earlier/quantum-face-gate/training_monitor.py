"""Show actual training progress and loss on the Jetson display."""
import argparse
import json
from pathlib import Path
import tkinter as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--title", default="CelebA | Quantum Face Detector Training")
    parser.add_argument("--heading", default="CelebA — 8-qubit face detection training")
    args = parser.parse_args()
    root = tk.Tk()
    root.title(args.title)
    root.geometry("820x600+20+40")
    canvas = tk.Canvas(root, bg="#111827", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    def update():
        canvas.delete("all")
        def text(x, y, value, size=15, color="#e5e7eb"):
            canvas.create_text(x, y, text=value, anchor="nw", fill=color, font=("DejaVu Sans", size))
        text(30, 22, args.heading, 21, "#60a5fa")
        text(30, 63, "No registration • No FaceNet • Direct quantum measurement", 13)
        try:
            state = json.loads((args.bundle / "progress.json").read_text())
            text(30, 105, f"{state['phase']}   |   Epoch {state.get('epoch', 0)} / {state['epochs']}", 18)
            text(30, 143, f"Elapsed: {state['elapsed_s']:.0f} seconds   |   {state.get('backend', 'CPU quantum simulator')}", 12)
            text(30, 173, f"Train: {state.get('train_count', '…')}   Calibration: {state.get('calibration_count', '…')}   Held out: {state.get('heldout_count', '…')}", 13)
            history = state.get("history", [])
            canvas.create_rectangle(70, 245, 770, 490, outline="#6b7280")
            text(70, 211, "Training loss", 14)
            if history:
                maximum = max(0.1, max(row["train_loss"] for row in history)*1.1)
                points = []
                for row in history:
                    points.extend([70 + (row["epoch"]-1)/max(1, state['epochs']-1)*700,
                                   490 - row['train_loss']/maximum*245])
                if len(points) >= 4:
                    canvas.create_line(*points, fill="#34d399", width=3)
                text(78, 253, f"Latest loss: {history[-1]['train_loss']:.4f}", 13, "#34d399")
                text(30, 520, f"Training accuracy: {history[-1]['train_accuracy']:.1%}", 16)
            if state.get("evaluation"):
                text(30, 555, f"Held-out crop accuracy: {state['evaluation']['accuracy']:.1%}   |   Full-frame accuracy not established", 12, "#fbbf24")
        except (FileNotFoundError, ValueError):
            text(30, 115, "Preparing dataset / waiting for training to start…", 17)
        root.after(700, update)
    update()
    root.mainloop()


if __name__ == "__main__":
    main()
