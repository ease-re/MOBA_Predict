import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from PIL import Image, ImageTk
import cv2
if __package__:
    from .core import Recognizer, read_image, annotate, write_result
else:
    from core import Recognizer, read_image, annotate, write_result


class App:
    def __init__(self, root):
        self.root = root
        root.title("小地图英雄识别")
        root.geometry("1050x720")
        self.model = Recognizer()
        self.image = None
        self.roi = None
        self.found = None
        self.path = None
        self.drag = None
        self.scale = 1
        self.offset = (0, 0)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        for label, command in [("打开图片", self.open), ("框选小地图", self.select),
                               ("使用整图", self.full), ("开始识别", self.run), ("保存结果", self.save)]:
            ttk.Button(bar, text=label, command=command).pack(side="left", padx=4)
        self.status = tk.StringVar(value="打开实战截图或小地图图片")
        ttk.Label(root, textvariable=self.status, padding=6).pack(fill="x")
        self.canvas = tk.Canvas(root, bg="#20252b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.render())
        self.canvas.bind("<ButtonPress-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.end)
        self.list = tk.Listbox(root, height=5)
        self.list.pack(fill="x")

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("全部", "*.*")])
        if not path:
            return
        try:
            self.image = read_image(path)
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            return
        self.path = path
        self.roi = None
        self.found = None
        self.selecting = False
        self.list.delete(0, "end")
        self.status.set("图片已打开。整图为截图时，请框选小地图。")
        self.render()

    selecting = False

    def select(self):
        if self.image is not None:
            self.selecting = True
            self.found = None
            self.list.delete(0, "end")
            self.status.set("在图片上拖动鼠标框选小地图")
            self.render()

    def full(self):
        self.roi = None
        self.selecting = False
        self.found = None
        self.list.delete(0, "end")
        self.render()

    def render(self):
        if self.image is None:
            return
        img = self.image
        if self.found is not None:
            img = annotate(img, self.found)
        h, w = img.shape[:2]
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.scale = min(cw/w, ch/h)
        nw, nh = max(1, int(w*self.scale)), max(1, int(h*self.scale))
        self.offset = ((cw-nw)//2, (ch-nh)//2)
        rgb = cv2.cvtColor(cv2.resize(img, (nw, nh)), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(*self.offset, image=self.photo, anchor="nw")
        if self.roi and not self.selecting:
            x, y, rw, rh = self.roi
            a, b = self.offset
            self.canvas.create_rectangle(a+x*self.scale, b+y*self.scale,
                                         a+(x+rw)*self.scale, b+(y+rh)*self.scale,
                                         outline="yellow", width=2)

    def point(self, e):
        h, w = self.image.shape[:2]
        return (max(0, min(w, int((e.x-self.offset[0])/self.scale))),
                max(0, min(h, int((e.y-self.offset[1])/self.scale))))

    def start(self, e):
        if self.image is not None and self.selecting:
            self.drag = self.point(e)

    def move(self, e):
        if self.drag is not None:
            self.canvas.delete("selection")
            x, y = self.drag
            a, b = self.offset
            self.canvas.create_rectangle(a+x*self.scale, b+y*self.scale, e.x, e.y,
                                         outline="yellow", width=2, tags="selection")

    def end(self, e):
        if self.drag is None:
            return
        x, y = self.drag
        xx, yy = self.point(e)
        self.drag = None
        if abs(xx-x) >= 12 and abs(yy-y) >= 12:
            self.roi = (min(x, xx), min(y, yy), abs(xx-x), abs(yy-y))
            self.selecting = False
            self.status.set("已选小地图，可以开始识别")
        self.render()

    def run(self):
        if self.image is None:
            return
        if self.selecting:
            self.status.set("请先完成框选")
            return
        self.status.set("正在识别……")
        self.root.update_idletasks()
        img = self.image
        if self.roi:
            x, y, w, h = self.roi
            img = img[y:y+h, x:x+w]
        try:
            found = self.model.detect(img)
            self.found = []
            dx, dy = self.roi[:2] if self.roi else (0, 0)
            for d in found:
                x1, y1, x2, y2 = d["box"]
                self.found.append(dict(d, box=[x1+dx, y1+dy, x2+dx, y2+dy]))
            self.list.delete(0, "end")
            for d in self.found:
                self.list.insert("end", f'{d["team"]}  {d["name"]}   相似度 {d["score"]:.3f}')
            self.status.set(f"识别到 {len(found)} 个图标。低清或遮挡图标可能识别失败。")
            self.render()
        except Exception as e:
            messagebox.showerror("识别失败", str(e))

    def save(self):
        if self.found is None:
            return
        folder = filedialog.askdirectory(title="选择结果保存目录")
        if folder:
            try:
                write_result(self.image, self.found, Path(folder))
                self.status.set(f"已保存至 {folder}")
            except Exception as e:
                messagebox.showerror("保存失败", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
