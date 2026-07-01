import cv2
import json
import os
import tkinter as tk
from tkinter import messagebox

CFG_PATH = os.path.join(os.path.dirname(__file__), "camera_config.json")


def probe_cameras(max_index=8):
    devices = []
    for i in range(max_index + 1):
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        except Exception:
            cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            devices.append((i, f"{w}x{h}"))
        cap.release()
    return devices


def save_selection(idx):
    try:
        with open(CFG_PATH, "w") as f:
            json.dump({"camera_index": int(idx)}, f)
        messagebox.showinfo("Saved", f"Camera {idx} saved to {CFG_PATH}")
    except Exception as e:
        messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Select Camera")

    devices = probe_cameras(8)

    if not devices:
        messagebox.showerror("No cameras found", "No usable cameras were detected.")
        root.destroy()
    else:
        lb = tk.Listbox(root, width=40, height=8)
        for idx, res in devices:
            lb.insert(tk.END, f"{idx} - {res}")
        lb.pack(padx=10, pady=10)

        def on_use():
            try:
                sel = lb.curselection()
                if not sel:
                    messagebox.showwarning("Select", "Please select a camera from the list.")
                    return
                idx = devices[sel[0]][0]
                save_selection(idx)
                root.quit()
            except Exception as e:
                messagebox.showerror("Error", str(e))

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=6)
        use_btn = tk.Button(btn_frame, text="Use Selected", command=on_use)
        use_btn.pack(side=tk.LEFT, padx=6)
        cancel_btn = tk.Button(btn_frame, text="Cancel", command=root.destroy)
        cancel_btn.pack(side=tk.LEFT, padx=6)

        root.mainloop()
