# ملخص عربي — Multi-Object Detection and Tracking

## Main Pipeline

```text
Detections
→
Kalman prediction
→
Gating
→
Hungarian assignment
→
Track update
→
Lifecycle management
```

## Kalman State

```text
x = [cx, cy, vx, vy, width, height]
```

## Association

```text
cost
=
IoU cost
+
center-distance cost
+
uncertainty cost
```

## Lifecycle

```text
Tentative
→
Confirmed
→
Predicted during missed detections
→
Deleted after max_age
```

## Metrics

```text
Detection:
Precision, Recall, F1
```

```text
Tracking:
MOTA, MOTP, ID switches,
fragmentations, ID F1,
center error
```

## أهم نقطة

```text
Good boxes do not guarantee good identities.
```

لازم نقيس detection quality وtracking identity مع بعض، خصوصاً وقت crossing والـ occlusion.

الشرح الكامل و60 سؤال مع الإجابات موجودة داخل README.
