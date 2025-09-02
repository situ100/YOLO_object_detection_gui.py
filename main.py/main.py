import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from ultralytics import YOLO


class YOLODetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv9m - Wykrywanie Obiektów")
        self.root.geometry("800x700")

       
        try:
            self.model = YOLO('yolov9m.pt')
            print("Model YOLOv9m załadowany pomyślnie!")
            print(f"Liczba klas: {len(self.model.names)}")
        except Exception as e:
            print(f"Błąd podczas ładowania modelu YOLOv9m: {e}")
            messagebox.showerror("Błąd", f"Nie można załadować modelu YOLOv9m: {e}")
            self.model = None

        self.cap = None
        self.running = False
        self.thread = None

        
        self.confidence_threshold = 0.5  
        self.detection_count = 0 

        self.setup_ui()

    def setup_ui(self):
        
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)

        
        title_label = ttk.Label(main_frame, text="YOLOv9m - Wykrywanie Obiektów (Wysoka Dokładność)",
                                font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 10))

        
        self.video_frame = ttk.Frame(main_frame, relief="solid", borderwidth=2)
        self.video_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))

        
        self.video_label = ttk.Label(self.video_frame,
                                     text="Kliknij 'Start' aby włączyć kamerę\n(Model YOLOv9m - wysokiej dokładności)",
                                     font=("Arial", 12), anchor="center")
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

        
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=2, column=0, pady=(0, 10))

       
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(pady=(0, 10))

        
        self.start_button = ttk.Button(button_frame, text="Start", command=self.start_camera)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))

        
        self.stop_button = ttk.Button(button_frame, text="Stop", command=self.stop_camera)
        self.stop_button.pack(side=tk.LEFT)
        self.stop_button.config(state="disabled")

        
        confidence_frame = ttk.LabelFrame(control_frame, text="Ustawienia wykrywania", padding="5")
        confidence_frame.pack(fill="x", pady=(0, 10))

        
        ttk.Label(confidence_frame, text="Próg pewności:").pack(side=tk.LEFT, padx=(0, 10))

        self.confidence_var = tk.DoubleVar(value=self.confidence_threshold)
        self.confidence_scale = ttk.Scale(confidence_frame, from_=0.1, to=0.9,
                                          variable=self.confidence_var, orient=tk.HORIZONTAL, length=200)
        self.confidence_scale.pack(side=tk.LEFT, padx=(0, 10))

        self.confidence_label = ttk.Label(confidence_frame, text=f"{self.confidence_threshold:.1f}")
        self.confidence_label.pack(side=tk.LEFT)

        
        self.confidence_scale.config(command=self.update_confidence)

        
        info_frame = ttk.LabelFrame(main_frame, text="Wykryte obiekty (YOLOv9m)", padding="5")
        info_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        info_frame.columnconfigure(0, weight=1)

       
        self.info_label = ttk.Label(info_frame, text="Gotowy do wykrywania obiektów z wysoką dokładnością",
                                    font=("Arial", 10), wraplength=700)
        self.info_label.grid(row=0, column=0, sticky=(tk.W, tk.E))

       
        self.stats_label = ttk.Label(info_frame, text="Model: YOLOv9m | Tryb: Wysoka dokładność",
                                     font=("Arial", 9), foreground="gray")
        self.stats_label.grid(row=1, column=0, sticky=(tk.W, tk.E))

    def update_confidence(self, value):
        
        self.confidence_threshold = float(value)
        self.confidence_label.config(text=f"{self.confidence_threshold:.1f}")

    def start_camera(self):
        if self.model is None:
            messagebox.showerror("Błąd", "Model YOLOv9m nie został załadowany!")
            return

        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Błąd", "Nie można otworzyć kamery!")
            return

        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        
        self.detection_count = 0

        
        self.running = True
        self.thread = threading.Thread(target=self.video_loop)
        self.thread.daemon = True
        self.thread.start()

        
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.confidence_scale.config(state="disabled")
        self.info_label.config(text="Kamera włączona - wykrywanie obiektów z YOLOv9m...")

    def stop_camera(self):
        
        self.running = False
        if self.thread:
            self.thread.join()

        
        if self.cap:
            self.cap.release()
            self.cap = None

        
        self.video_label.config(image="", text="Kamera zatrzymana")
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.confidence_scale.config(state="normal")
        self.info_label.config(text="Kamera wyłączona")
        self.stats_label.config(text=f"Model: YOLOv9m | Łącznie wykryto: {self.detection_count} obiektów")

    def video_loop(self):
        frame_count = 0
        total_inference_time = 0

        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            try:
                frame_count += 1
                start_time = time.time()

                
                results = self.model(frame, conf=self.confidence_threshold, verbose=False)
                inference_time = time.time() - start_time
                total_inference_time += inference_time

                
                annotated_frame = results[0].plot()

                
                detected_objects = []
                current_frame_detections = 0

                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = self.model.names[class_id]

                        if confidence >= self.confidence_threshold:
                            detected_objects.append(f"{class_name} ({confidence:.3f})")
                            current_frame_detections += 1

                self.detection_count += current_frame_detections

                avg_inference_time = total_inference_time / frame_count if frame_count > 0 else 0
                fps = 1 / avg_inference_time if avg_inference_time > 0 else 0

                
                if detected_objects:
                    info_text = f"Wykryto ({len(detected_objects)}): {', '.join(detected_objects[:5])}"
                    if len(detected_objects) > 5:
                        info_text += f" + {len(detected_objects) - 5} więcej..."
                else:
                    info_text = f"Brak wykrytych obiektów (próg: {self.confidence_threshold:.1f})"

                
                stats_text = (f"Model: YOLOv9m | FPS: {fps:.1f} | "
                              f"Inference: {inference_time * 1000:.1f}ms | "
                              f"Łącznie: {self.detection_count}")

                
                self.root.after(0, self.update_info, info_text)
                self.root.after(0, self.update_stats, stats_text)

                
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)

                
                pil_image.thumbnail((800, 600), Image.Resampling.LANCZOS)

                
                photo = ImageTk.PhotoImage(pil_image)

                
                self.root.after(0, self.update_image, photo)

            except Exception as e:
                print(f"Błąd podczas przetwarzania klatki: {e}")


            time.sleep(0.05)

    def update_image(self, photo):
        self.video_label.config(image=photo, text="")
        self.video_label.image = photo 

    def update_info(self, text):
        self.info_label.config(text=text)

    def update_stats(self, text):
        self.stats_label.config(text=text)

    def on_closing(self):
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = YOLODetectorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
