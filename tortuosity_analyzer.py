"""
Tortuosity Analyzer - Damar Kıvrım Ölçümü
Cost Map + Dijkstra tabanlı sağlam yol bulma

Yaklaşım:
  1. Binary mask → Morphological closing (kopukluk onarımı)
  2. Skeletonize → Damar merkez çizgisi
  3. Distance transform → Cost map oluştur
  4. route_through_array (Dijkstra) → Her zaman yol bulur
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.graph import route_through_array


class TortuosityAnalyzer:
    def __init__(self):
        self.vessel_mask = None
        self.skeleton = None
        self.cost_map = None

    def set_vessel_data(self, vessel_mask, contours=None):
        """
        Vessel mask'ı ayarla ve cost map oluştur.

        Args:
            vessel_mask: Binary vessel mask (0/255)
            contours: Geriye uyumluluk için korundu, kullanılmıyor
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.vessel_mask = cv2.morphologyEx(vessel_mask, cv2.MORPH_CLOSE, kernel)

        self._create_skeleton()
        self._build_cost_map()

        skel_px = int(np.sum(self.skeleton > 0))
        vessel_px = int(np.sum(self.vessel_mask > 0))
        print(f"Tortuosity hazır: vessel={vessel_px}, skeleton={skel_px} piksel")

    def _create_skeleton(self):
        """Damar merkez çizgisini oluştur."""
        binary = (self.vessel_mask > 128).astype(bool)
        if np.sum(binary) == 0:
            self.skeleton = np.zeros_like(self.vessel_mask)
            return
        self.skeleton = skeletonize(binary).astype(np.uint8) * 255

    def _build_cost_map(self):
        """
        Distance transform tabanlı maliyet haritası.

        Skeleton pikseli  → 1    (en tercih edilen)
        Vessel pikseli    → 5    (kabul edilebilir)
        Yakın bölge 0-15px→ 30+  (kopukluk geçişi, cezalı)
        Uzak bölge >15px  → 500+ (güçlü caydırıcı)
        """
        h, w = self.vessel_mask.shape[:2]

        inverted = (255 - self.vessel_mask).astype(np.uint8)
        dist = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)

        self.cost_map = np.full((h, w), 500.0, dtype=np.float64)

        self.cost_map[self.skeleton > 0] = 1.0

        vessel_only = (self.vessel_mask > 0) & (self.skeleton == 0)
        self.cost_map[vessel_only] = 5.0

        near = (dist > 0) & (dist <= 15)
        self.cost_map[near] = 30.0 + dist[near] * 10.0

        far = dist > 15
        self.cost_map[far] = 500.0 + dist[far] * 30.0

    def _snap_to_vessel(self, point, max_radius=50):
        """Tıklanan noktayı en yakın damar pikseline çek."""
        x, y = point
        h, w = self.vessel_mask.shape
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))

        if self.vessel_mask[y, x] > 0:
            return (x, y)

        r = min(max_radius, min(h, w) // 2)
        y1, y2 = max(0, y - r), min(h, y + r + 1)
        x1, x2 = max(0, x - r), min(w, x + r + 1)

        local = self.vessel_mask[y1:y2, x1:x2]
        vy, vx = np.where(local > 0)

        if len(vy) == 0:
            return (x, y)

        vx_g = vx + x1
        vy_g = vy + y1
        dists = (vx_g - x) ** 2 + (vy_g - y) ** 2
        idx = int(np.argmin(dists))
        return (int(vx_g[idx]), int(vy_g[idx]))

    def find_vessel_path(self, start_point, end_point):
        """
        Cost map üzerinde en düşük maliyetli yolu bul.
        Arama, iki nokta etrafındaki yerel bounding box ile sınırlanır.
        Bu sayede yakın waypoint'ler arasında uzak damarlardan dolaşma engellenir.
        """
        if self.cost_map is None:
            return None

        s = self._snap_to_vessel(start_point)
        e = self._snap_to_vessel(end_point)

        h, w = self.cost_map.shape

        span = max(abs(s[0] - e[0]), abs(s[1] - e[1]), 1)
        pad = max(int(span * 0.5), 30)

        rx1 = max(0, min(s[0], e[0]) - pad)
        ry1 = max(0, min(s[1], e[1]) - pad)
        rx2 = min(w, max(s[0], e[0]) + pad + 1)
        ry2 = min(h, max(s[1], e[1]) + pad + 1)

        local_cost = self.cost_map[ry1:ry2, rx1:rx2].copy()

        start_rc = (s[1] - ry1, s[0] - rx1)
        end_rc = (e[1] - ry1, e[0] - rx1)

        try:
            path_rc, _ = route_through_array(
                local_cost,
                start_rc,
                end_rc,
                fully_connected=True,
                geometric=True,
            )
            path_xy = [(int(c) + rx1, int(r) + ry1) for r, c in path_rc]
            return path_xy
        except Exception as ex:
            print(f"route_through_array hatası: {ex}")
            return None

    def calculate_tortuosity(self, start_point, end_point, method=None):
        """
        İki nokta arası kıvrım oranını hesapla.
        Her zaman geçerli bir sonuç döndürür.
        """
        return self.calculate_tortuosity_multi([start_point, end_point])

    def calculate_tortuosity_multi(self, points):
        """
        N nokta (waypoint) üzerinden kıvrım oranını hesapla.
        Ardışık nokta çiftleri arasında yol bulur ve birleştirir.

        Args:
            points: [(x,y), ...] en az 2 eleman

        Returns:
            dict: start_point, end_point, waypoints, vessel_path,
                  direct_distance, vessel_distance, tortuosity_ratio, method
        """
        if len(points) < 2:
            return None

        start_point = points[0]
        end_point = points[-1]
        waypoints = points[1:-1]

        full_path = []
        total_vessel = 0.0

        for i in range(len(points) - 1):
            seg = self.find_vessel_path(points[i], points[i + 1])
            if seg is None or len(seg) < 2:
                seg = [points[i], points[i + 1]]

            total_vessel += self._path_length(seg)

            if full_path:
                seg = seg[1:]
            full_path.extend(seg)

        direct_distance = np.sqrt(
            (end_point[0] - start_point[0]) ** 2
            + (end_point[1] - start_point[1]) ** 2
        )
        ratio = total_vessel / direct_distance if direct_distance > 0 else 1.0

        display_path = self._smooth_path(full_path)

        return {
            "start_point": start_point,
            "end_point": end_point,
            "waypoints": waypoints,
            "vessel_path": display_path,
            "direct_distance": direct_distance,
            "vessel_distance": total_vessel,
            "tortuosity_ratio": ratio,
            "method": "cost_map_dijkstra",
        }

    def _path_length(self, path):
        """Piksel yolunun geometrik uzunluğu."""
        total = 0.0
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            total += np.sqrt(dx * dx + dy * dy)
        return total

    def _smooth_path(self, path, window=5):
        """Moving average ile yolu görsel olarak düzleştir."""
        n = len(path)
        if n <= window * 2 + 1:
            return path

        arr = np.array(path, dtype=np.float64)
        sm = arr.copy()

        for i in range(window, n - window):
            sm[i] = np.mean(arr[i - window : i + window + 1], axis=0)

        result = [(int(round(x)), int(round(y))) for x, y in sm]
        result[0] = path[0]
        result[-1] = path[-1]
        return result

    def visualize_analysis(self, image, results):
        """Analiz sonuçlarını görüntü üzerine çiz."""
        if results is None:
            return image

        vis = image.copy()
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        start = results["start_point"]
        end = results["end_point"]
        waypoints = results.get("waypoints", [])

        # Direkt çizgi: ilk → son (beyaz)
        cv2.line(vis, start, end, (255, 255, 255), 2, cv2.LINE_AA)

        # Damar yolu (cyan)
        path = results.get("vessel_path", [])
        if len(path) > 1:
            pts = np.array(path, np.int32)
            cv2.polylines(vis, [pts], False, (0, 255, 255), 3, cv2.LINE_AA)

        # Başlangıç (yeşil)
        cv2.circle(vis, start, 8, (0, 255, 0), -1)
        cv2.circle(vis, start, 10, (255, 255, 255), 2)

        # Ara noktalar (sarı)
        for wp in waypoints:
            cv2.circle(vis, wp, 6, (0, 255, 255), -1)
            cv2.circle(vis, wp, 8, (255, 255, 255), 2)

        # Bitiş (kırmızı)
        cv2.circle(vis, end, 8, (0, 0, 255), -1)
        cv2.circle(vis, end, 10, (255, 255, 255), 2)

        # Bilgi paneli
        ratio = results["tortuosity_ratio"]
        direct = results["direct_distance"]
        vessel = results["vessel_distance"]
        n_wp = len(waypoints)

        overlay = vis.copy()
        panel_h = 105 if n_wp > 0 else 85
        cv2.rectangle(overlay, (5, 5), (280, panel_h), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)

        cv2.putText(
            vis, f"Direct: {direct:.1f} px", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            vis, f"Vessel: {vessel:.1f} px", (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            vis, f"Tortuosity: {ratio:.3f}", (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )
        if n_wp > 0:
            cv2.putText(
                vis, f"Waypoints: {n_wp}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )

        return vis

    def get_debug_info(self):
        """Debug bilgileri."""
        if self.vessel_mask is None:
            return "Vessel mask ayarlanmamış"
        v = int(np.sum(self.vessel_mask > 0))
        s = int(np.sum(self.skeleton > 0)) if self.skeleton is not None else 0
        return f"Vessel: {v} px, Skeleton: {s} px"