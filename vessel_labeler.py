"""
Damar Etiketleme Uygulaması
Atar damar (Kırmızı) / Toplar damar (Mavi) etiketleme
TortuosityAnalyzer (Dijkstra) tabanlı damar takibi + flood-fill doldurma
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QFileDialog, QScrollArea, QFrame,
    QButtonGroup, QMessageBox, QStatusBar, QSizePolicy, QToolBar,
    QAction, QSpinBox
)
from PyQt5.QtCore import Qt, QPoint, pyqtSignal, QSize
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QCursor, QIcon, QFont
)

from tortuosity_analyzer import TortuosityAnalyzer


# ─── Sabitler ────────────────────────────────────────────────────────────────
ARTERY_COLOR   = (  0,   0, 255)   # Kırmızı  – BGR (R kanalı = index 2)
VEIN_COLOR     = (255,   0,   0)   # Mavi     – BGR (B kanalı = index 0)
FILL_THICKNESS = 3   # Yol çizgi kalınlığı (piksel)


# ─── Görüntü Canvas ──────────────────────────────────────────────────────────
class ImageCanvas(QLabel):
    pointSelected = pyqtSignal(QPoint)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.setMouseTracking(True)
        self.zoom = 1.0
        self._pixmap_base = None
        self.setCursor(Qt.CrossCursor)

    def set_pixmap(self, pixmap):
        self._pixmap_base = pixmap
        self._update()

    def _update(self):
        if self._pixmap_base:
            w = int(self._pixmap_base.width()  * self.zoom)
            h = int(self._pixmap_base.height() * self.zoom)
            self.setPixmap(self._pixmap_base.scaled(
                w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.resize(w, h)

    def set_zoom(self, z):
        self.zoom = max(0.2, min(4.0, z))
        self._update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap_base:
            # Zoom dönüşümünü tersine çevir → orijinal koordinat
            x = int(event.x() / self.zoom)
            y = int(event.y() / self.zoom)
            self.pointSelected.emit(QPoint(x, y))

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.ControlModifier:
            self.set_zoom(self.zoom * (1.1 if delta > 0 else 0.9))
        else:
            super().wheelEvent(event)


# ─── Ana Pencere ─────────────────────────────────────────────────────────────
class VesselLabeler(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Damar Etiketleme  –  Atar / Toplar Damar")
        self.setMinimumSize(1100, 750)

        # Durum
        self.orig_image   = None   # BGR, orijinal
        self.display_img  = None   # BGR, overlay gösterim
        self.label_mask   = None   # BGR, kayıt maskesi (siyah zemin)
        self.vessel_mask  = None   # binary
        self.analyzer     = TortuosityAnalyzer()
        self.undo_stack   = []     # (display_img kopyası, label_mask kopyası)
        self.pending_pt   = None   # İlk seçilen nokta
        self.current_mode = "artery"  # "artery" | "vein"
        self.fill_radius  = FILL_THICKNESS
        self.image_path   = None   # Açık görüntünün tam yolu

        self._build_ui()
        self._apply_style()

    # ── UI İnşası ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Sol panel – araçlar
        panel = self._build_left_panel()
        main_layout.addWidget(panel)

        # Sağ – görüntü
        scroll = QScrollArea()
        scroll.setWidgetResizable(False)
        scroll.setAlignment(Qt.AlignCenter)
        self.canvas = ImageCanvas()
        self.canvas.pointSelected.connect(self._on_point_selected)
        scroll.setWidget(self.canvas)
        main_layout.addWidget(scroll, 1)

        # Durum çubuğu
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Görüntü açın  →  İki nokta seçin  →  Damarı boyayın")

    def _build_left_panel(self):
        panel = QFrame()
        panel.setFixedWidth(200)
        panel.setObjectName("LeftPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(10)

        # Başlık
        title = QLabel("DAMAR\nETİKETLEME")
        title.setObjectName("Title")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        layout.addWidget(self._separator())

        # Dosya
        btn_open = QPushButton("📂  Görüntü Aç")
        btn_open.clicked.connect(self._open_image)
        layout.addWidget(btn_open)

        layout.addWidget(self._separator())

        # Mod seçimi
        lbl_mode = QLabel("Etiket Türü")
        lbl_mode.setObjectName("SectionLabel")
        layout.addWidget(lbl_mode)

        self.btn_artery = QPushButton("🔴  Atar Damar")
        self.btn_artery.setCheckable(True)
        self.btn_artery.setChecked(True)
        self.btn_artery.setObjectName("ArteryBtn")
        self.btn_artery.clicked.connect(lambda: self._set_mode("artery"))
        layout.addWidget(self.btn_artery)

        self.btn_vein = QPushButton("🔵  Toplar Damar")
        self.btn_vein.setCheckable(True)
        self.btn_vein.setObjectName("VeinBtn")
        self.btn_vein.clicked.connect(lambda: self._set_mode("vein"))
        layout.addWidget(self.btn_vein)

        layout.addWidget(self._separator())

        # Çizgi kalınlığı
        lbl_thick = QLabel("Çizgi Kalınlığı")
        lbl_thick.setObjectName("SectionLabel")
        layout.addWidget(lbl_thick)

        self.spin_thick = QSpinBox()
        self.spin_thick.setRange(1, 20)
        self.spin_thick.setValue(FILL_THICKNESS)
        self.spin_thick.valueChanged.connect(lambda v: setattr(self, 'fill_radius', v))
        layout.addWidget(self.spin_thick)

        layout.addWidget(self._separator())

        # Zoom
        lbl_zoom = QLabel("Zoom")
        lbl_zoom.setObjectName("SectionLabel")
        layout.addWidget(lbl_zoom)

        zoom_layout = QHBoxLayout()
        btn_zm = QPushButton("−")
        btn_zp = QPushButton("+")
        btn_z1 = QPushButton("1:1")
        btn_zm.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.zoom * 0.8))
        btn_zp.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.zoom * 1.25))
        btn_z1.clicked.connect(lambda: self.canvas.set_zoom(1.0))
        for b in (btn_zm, btn_zp, btn_z1):
            b.setFixedHeight(28)
            zoom_layout.addWidget(b)
        layout.addLayout(zoom_layout)

        layout.addWidget(self._separator())

        # Undo / Temizle
        btn_undo = QPushButton("↩  Geri Al  (Ctrl+Z)")
        btn_undo.clicked.connect(self._undo)
        layout.addWidget(btn_undo)

        btn_clear = QPushButton("🗑  Tümünü Temizle")
        btn_clear.clicked.connect(self._clear_all)
        layout.addWidget(btn_clear)

        layout.addWidget(self._separator())

        # Kaydet
        btn_save = QPushButton("💾  Maskeyi Kaydet")
        btn_save.setObjectName("SaveBtn")
        btn_save.clicked.connect(self._save_mask)
        layout.addWidget(btn_save)

        btn_save_overlay = QPushButton("🖼  Overlay Kaydet")
        btn_save_overlay.clicked.connect(self._save_overlay)
        layout.addWidget(btn_save_overlay)

        layout.addStretch()

        # Nokta bilgisi
        self.lbl_point = QLabel("Nokta: –")
        self.lbl_point.setObjectName("InfoLabel")
        self.lbl_point.setWordWrap(True)
        layout.addWidget(self.lbl_point)

        return panel

    def _separator(self):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("Separator")
        return line

    def _apply_style(self):
        self.setStyleSheet("""
        QMainWindow { background: #0f0f14; }
        #LeftPanel {
            background: #13131a;
            border-right: 1px solid #2a2a3a;
        }
        #Title {
            font-family: 'Courier New', monospace;
            font-size: 15px;
            font-weight: bold;
            color: #e0e0f0;
            letter-spacing: 2px;
            padding: 8px 0;
        }
        #SectionLabel {
            color: #6a6a8a;
            font-size: 10px;
            font-family: 'Courier New', monospace;
            letter-spacing: 1px;
            text-transform: uppercase;
        }
        #Separator { background: #22223a; max-height: 1px; border: none; }
        #InfoLabel { color: #5a5a7a; font-size: 10px; font-family: monospace; }

        QPushButton {
            background: #1e1e2e;
            color: #c0c0d8;
            border: 1px solid #2e2e4e;
            border-radius: 6px;
            padding: 8px 6px;
            font-size: 12px;
        }
        QPushButton:hover { background: #28283e; border-color: #4a4a6a; }
        QPushButton:pressed { background: #141424; }

        #ArteryBtn:checked {
            background: #3a1020;
            border: 1px solid #cc3333;
            color: #ff6666;
        }
        #VeinBtn:checked {
            background: #101030;
            border: 1px solid #3366cc;
            color: #6699ff;
        }
        #SaveBtn {
            background: #1a2e1a;
            border: 1px solid #2a6a2a;
            color: #66cc66;
        }
        #SaveBtn:hover { background: #223a22; }

        QSpinBox {
            background: #1e1e2e;
            color: #c0c0d8;
            border: 1px solid #2e2e4e;
            border-radius: 4px;
            padding: 4px;
        }
        QScrollArea { background: #0a0a10; border: none; }
        QStatusBar { background: #0f0f14; color: #5a5a7a; font-size: 11px; }
        """)

    # ── Görüntü Açma ──────────────────────────────────────────────────────────
    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Görüntü Aç", "",
            "Görüntüler (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "Hata", "Görüntü yüklenemedi.")
            return

        self.orig_image  = img.copy()
        self.display_img = img.copy()
        self.label_mask  = np.zeros_like(img)
        self.undo_stack.clear()
        self.pending_pt  = None
        self.image_path  = Path(path)   # ← kayıt için sakla

        self._extract_vessel_mask(img)
        self._refresh_canvas()
        self.status.showMessage(f"Yüklendi: {Path(path).name}  |  {img.shape[1]}×{img.shape[0]} px")

    def _extract_vessel_mask(self, img):
        """Yeşil kontur piksellerinden binary vessel mask oluştur.
        Optic disk maskeden SİLİNMEZ — sadece cost_map'te yüksek ceza verilir.
        Böylece damar kökleri kopmaz ama Dijkstra oradan geçmez.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 1. Yeşil kontur pikselleri (HSV)
        vessel = cv2.inRange(hsv, (35, 120, 80), (85, 255, 255))

        # 2. Morfolojik kapama + dilasyon
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        vessel = cv2.morphologyEx(vessel, cv2.MORPH_CLOSE, k1)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        vessel = cv2.dilate(vessel, k2, iterations=1)

        self.vessel_mask = vessel
        self.analyzer.set_vessel_data(vessel)

        # 3. Optic disk tespiti → cost_map'e yüksek ceza (silmiyoruz!)
        optic_mask = self._detect_optic_disk(hsv)
        if optic_mask is not None and self.analyzer.cost_map is not None:
            # İç kısmı çok pahalı yap (geçilebilir ama Dijkstra kaçınır)
            self.analyzer.cost_map[optic_mask > 0] = 50000.0
            print(f"Optic disk ceza: {int(np.sum(optic_mask>0))} piksel")

        vp = int(np.sum(vessel > 0))
        print(f"Vessel mask: {vp} piksel")

    def _detect_optic_disk(self, hsv):
        """Görüntüdeki en büyük parlak dairesel bölge = optic disk.
        Sadece iç kısmını döndürür (kenar damarlarına dokunmaz).
        """
        v_channel = hsv[:, :, 2]
        bright = (v_channel > 150).astype(np.uint8) * 255
        # Gürültü temizle
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, k)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bright)
        if num_labels <= 1:
            return None

        sizes = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(sizes)) + 1
        optic = (labels == largest_idx).astype(np.uint8) * 255

        # Sadece iç kısım — kenarları erode et (damar kökleri korunur)
        k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        optic_inner = cv2.erode(optic, k_e, iterations=4)

        cx = int(centroids[largest_idx][0])
        cy = int(centroids[largest_idx][1])
        print(f"Optic disk merkez: ({cx},{cy}), alan: {stats[largest_idx, cv2.CC_STAT_AREA]} px")
        return optic_inner

    # ── Nokta Seçimi & Boyama ─────────────────────────────────────────────────
    def _on_point_selected(self, qpt):
        if self.orig_image is None:
            return
        x, y = qpt.x(), qpt.y()

        if self.pending_pt is None:
            # İlk nokta
            self.pending_pt = (x, y)
            self.lbl_point.setText(f"1. Nokta:\n({x}, {y})\n\nİkinci noktayı seçin...")
            self._draw_marker(x, y, "first")
            self._refresh_canvas()
            self.status.showMessage(f"1. nokta: ({x},{y})  –  Şimdi 2. noktayı tıklayın")
        else:
            # İkinci nokta – boya
            x1, y1 = self.pending_pt
            self.lbl_point.setText(f"Boyandı:\n({x1},{y1})\n→\n({x},{y})")
            self._push_undo()
            self._paint_vessel(x1, y1, x, y)
            self.pending_pt = None
            self._refresh_canvas()
            self.status.showMessage(f"Boyandı: ({x1},{y1}) → ({x},{y})  |  Undo: Ctrl+Z")

    def _paint_vessel(self, x1, y1, x2, y2):
        """Dijkstra yolu boyunca damarı boya."""
        color_bgr = ARTERY_COLOR if self.current_mode == "artery" else VEIN_COLOR

        path = self.analyzer.find_vessel_path((x1, y1), (x2, y2))

        if path is None or len(path) < 2:
            # Fallback: düz çizgi
            path = [(x1, y1), (x2, y2)]
            self.status.showMessage("⚠ Yol bulunamadı, düz çizgi çizildi")

        pts = np.array(path, dtype=np.int32)

        # display_img ve label_mask üzerine çiz
        cv2.polylines(self.display_img, [pts], False, color_bgr, self.fill_radius, cv2.LINE_AA)
        cv2.polylines(self.label_mask,  [pts], False, color_bgr, self.fill_radius, cv2.LINE_AA)

        # Başlangıç/bitiş işaretçi
        self._draw_marker(x1, y1, "done", on_display=True)
        self._draw_marker(x2, y2, "done", on_display=True)

    def _draw_marker(self, x, y, kind, on_display=False):
        img = self.display_img if on_display else self.display_img.copy()
        if kind == "first":
            cv2.circle(self.display_img, (x, y), 6, (0, 255, 255), -1)
            cv2.circle(self.display_img, (x, y), 8, (255, 255, 255), 1)
        else:
            cv2.circle(self.display_img, (x, y), 4, (255, 255, 0), -1)

    # ── Canvas Yenile ─────────────────────────────────────────────────────────
    def _refresh_canvas(self):
        if self.display_img is None:
            return
        rgb = cv2.cvtColor(self.display_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.canvas.set_pixmap(QPixmap.fromImage(qimg))

    # ── Mod ───────────────────────────────────────────────────────────────────
    def _set_mode(self, mode):
        self.current_mode = mode
        self.btn_artery.setChecked(mode == "artery")
        self.btn_vein.setChecked(mode == "vein")
        lbl = "Atar Damar 🔴" if mode == "artery" else "Toplar Damar 🔵"
        self.status.showMessage(f"Mod: {lbl}  –  İki nokta tıklayın")

    # ── Undo ──────────────────────────────────────────────────────────────────
    def _push_undo(self):
        self.undo_stack.append((
            self.display_img.copy(),
            self.label_mask.copy()
        ))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def _undo(self):
        if not self.undo_stack:
            self.status.showMessage("Geri alınacak işlem yok.")
            return
        self.display_img, self.label_mask = self.undo_stack.pop()
        self.pending_pt = None
        self._refresh_canvas()
        self.status.showMessage("↩ Geri alındı.")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self._undo()
        elif event.key() == Qt.Key_Escape:
            self.pending_pt = None
            if self.orig_image is not None:
                # Bekleyen işaretçiyi temizle
                self.display_img = self._merge_orig_with_mask()
                self._refresh_canvas()
            self.status.showMessage("İptal edildi.")
        super().keyPressEvent(event)

    def _merge_orig_with_mask(self):
        """Orijinal görüntü üzerine mevcut label maskesini uygula."""
        out = self.orig_image.copy()
        colored = self.label_mask > 0
        out[colored] = self.label_mask[colored]
        return out

    # ── Temizle ───────────────────────────────────────────────────────────────
    def _clear_all(self):
        if self.orig_image is None:
            return
        reply = QMessageBox.question(self, "Temizle", "Tüm etiketler silinsin mi?",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self._push_undo()
            self.display_img = self.orig_image.copy()
            self.label_mask  = np.zeros_like(self.orig_image)
            self.pending_pt  = None
            self._refresh_canvas()
            self.status.showMessage("Tüm etiketler temizlendi.")

    # ── Kaydet ────────────────────────────────────────────────────────────────
    def _save_mask(self):
        """Renkli maske + UNet tek kanallı maskeyi otomatik isimle kaydeder.
        Kayıt klasörü: görüntünün yanındaki masks/ alt klasörü.
        """
        if self.label_mask is None or self.image_path is None:
            return

        # masks/ klasörü oluştur (yoksa)
        masks_dir = self.image_path.parent / "masks"
        masks_dir.mkdir(exist_ok=True)

        stem = self.image_path.stem          # örn: "hasta_001"
        color_path = masks_dir / f"{stem}.png"
        unet_path  = masks_dir / f"{stem}_unet.png"

        # 1. Renkli maske (görsel kontrol)
        cv2.imwrite(str(color_path), self.label_mask)

        # 2. UNet maskesi: tek kanallı, 0=bg / 1=atar / 2=toplar
        unet_mask = np.zeros(self.label_mask.shape[:2], dtype=np.uint8)
        # Kırmızı piksel → sınıf 1 (atar damar)  BGR=(0,0,255)
        artery_px = (self.label_mask[:,:,2] > 128) &                     (self.label_mask[:,:,0] < 50)  &                     (self.label_mask[:,:,1] < 50)
        # Mavi piksel → sınıf 2 (toplar damar)  BGR=(255,0,0)
        vein_px   = (self.label_mask[:,:,0] > 128) &                     (self.label_mask[:,:,2] < 50)  &                     (self.label_mask[:,:,1] < 50)
        unet_mask[artery_px] = 1
        unet_mask[vein_px]   = 2
        # Gerçek eğitim dosyası (0/1/2 değerleri - siyah görünür, doğrudur)
        cv2.imwrite(str(unet_path), unet_mask)
        # Görsel doğrulama için x85 büyütülmüş renkli versiyon
        visual = np.zeros((*unet_mask.shape, 3), dtype=np.uint8)
        visual[unet_mask == 1] = (0, 0, 255)   # Kırmızı = atar
        visual[unet_mask == 2] = (255, 0, 0)   # Mavi = toplar
        visual_path = masks_dir / f"{stem}_unet_visual.png"
        cv2.imwrite(str(visual_path), visual)

        n_artery = int(np.sum(artery_px))
        n_vein   = int(np.sum(vein_px))
        self.status.showMessage(
            f"✓ Kaydedildi → masks/{stem}.png  |  "
            f"Atar: {n_artery}px  Toplar: {n_vein}px"
        )
        print(f"Renkli: {color_path}")
        print(f"UNet:   {unet_path}  (0=bg, 1=atar, 2=toplar)")

    def _save_overlay(self):
        if self.display_img is None or self.image_path is None:
            return
        overlays_dir = self.image_path.parent / "overlays"
        overlays_dir.mkdir(exist_ok=True)
        out_path = overlays_dir / self.image_path.name
        cv2.imwrite(str(out_path), self.display_img)
        self.status.showMessage(f"Overlay kaydedildi → overlays/{self.image_path.name}")


# ─── Başlat ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Damar Etiketleme")
    win = VesselLabeler()
    win.show()
    sys.exit(app.exec_())