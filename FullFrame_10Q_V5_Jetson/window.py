"""Tk display for Jetson's headless OpenCV build."""
import tkinter as tk
import cv2 as cv

class Window:
    def __init__(self,title):
        self.root=tk.Tk()
        self.root.title(title)
        self.label=tk.Label(self.root,borderwidth=0)
        self.label.pack()
        self.key=-1
        self.root.bind('<KeyPress>',self.on_key)
        self.root.protocol('WM_DELETE_WINDOW',self.stop)

    def stop(self):
        self.key=27

    def on_key(self,event):
        if event.char:
            self.key=ord(event.char)

    def show(self,frame):
        data=cv.imencode('.ppm',frame)[1].tobytes()
        self.image=tk.PhotoImage(data=data,format='PPM')
        self.label.configure(image=self.image)
        self.root.update()
        key,self.key=self.key,-1
        return key

    def close(self):
        self.root.destroy()
