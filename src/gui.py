import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from predict import predict_image

PREVIEW_SIZE = (320, 320)


def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )
    if not file_path:
        return

    try:
        label, output_path = predict_image(file_path)
    except Exception as exc:
        messagebox.showerror("Prediction Error", str(exc))
        return

    result_label.config(text=label)

    img = Image.open(output_path)
    img.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(img)
    image_label.config(image=photo)
    image_label.image = photo  # Keep a reference to prevent garbage collection


def main():
    global result_label, image_label

    root = tk.Tk()
    root.title("Kidney Stone Detection System")
    root.geometry("480x500")

    title = tk.Label(root, text="Kidney Stone Detection", font=("Arial", 16, "bold"))
    title.pack(pady=15)

    upload_btn = tk.Button(root, text="Upload CT Image", command=upload_image)
    upload_btn.pack(pady=8)

    result_label = tk.Label(root, text="Select a CT image to analyze.", font=("Arial", 13))
    result_label.pack(pady=12)

    image_label = tk.Label(root)
    image_label.pack(pady=10)

    root.mainloop()


if __name__ == "__main__":
    main()
