# Video Script — Retail Checkout Analytics (3 minutes)

**CSCI 4220U — Computer Vision Course Project**
**Sahil Bilai — 100881460**

---

## [0:00–0:20] Introduction (20 seconds)

**SLIDE: Title slide with project name**

> "Hi, I'm Sahil Bilai. My project is Retail Checkout Analytics — a computer vision system that estimates queue length and predicts wait times at retail checkouts using person detection and tracking."
>
> "The problem is simple: long checkout lines hurt customer satisfaction and revenue. My goal was to build a system that can automatically monitor queues from surveillance video and provide actionable metrics."

---

## [0:20–0:55] System Overview (35 seconds)

**SLIDE: Pipeline diagram showing the 4 stages**

> "The system works in four stages."
>
> "First, YOLOv8 detects people in each video frame. I use the nano variant pre-trained on COCO, which gives us real-time performance."
>
> "Second, the SORT algorithm tracks each person across frames. SORT uses a Kalman filter for motion prediction and the Hungarian algorithm to match detections to existing tracks based on IoU overlap."
>
> "Third, I define a Region of Interest — the checkout area — as a polygon. The system counts how many tracked people are inside this region at each moment."
>
> "Fourth, by recording when each person enters and exits the ROI, we compute individual wait times and service rates."

---

## [0:55–1:50] Demo (55 seconds)

**SCREEN RECORDING: Show the system running on Mall Dataset / synthetic video**

> "Let me show you the system in action."
>
> "Here you can see the input video being processed. The green polygon is the checkout ROI. Each person gets a colored bounding box with a unique track ID."
>
> "People inside the queue are labeled with a [Q] tag. The statistics panel on the right shows the live queue length, average wait time, service rate, and queue growth trend."
>
> "Watch as this person enters the queue — their ID stays consistent as SORT tracks them across frames. When they exit, the system records their wait time."
>
> [Point to the statistics panel]
>
> "The estimated wait time updates in real time. Right now, the system estimates a new person would wait about X seconds based on the current queue length and service rate — that's Little's Law in action."

**SLIDE: Summary plots (queue over time, wait distribution, arrivals vs departures)**

> "After processing, the system generates these summary plots. Top-left shows queue length over time. Top-right is the wait-time distribution. Bottom-left compares cumulative arrivals against departures. Bottom-right shows the queue growth trend."

---

## [1:50–2:25] Technical Details (35 seconds)

**SLIDE: Key equations and design decisions**

> "A few technical details worth highlighting."
>
> "For queue counting, I apply a minimum dwell-time filter — a person must stay in the ROI for at least 2 seconds before being counted. This filters out people just walking past the checkout area."
>
> "Wait-time estimation uses two approaches: direct measurement from entry-to-exit timestamps for completed visits, and Little's Law — queue length divided by service rate — for predicting wait times for new arrivals."
>
> "I chose SORT over DeepSORT because the queue scenario has relatively low occlusion compared to dense crowd scenes, and SORT's simplicity makes the system easier to understand and debug."

---

## [2:25–2:50] Results and Limitations (25 seconds)

**SLIDE: Performance table**

> "The full pipeline runs at about 40 FPS on GPU and 8 FPS on CPU — fast enough for real-time monitoring even on modest hardware."
>
> "The main limitations are occlusion in crowded queues, which causes lost tracks and identity switches, and the need to manually define the ROI for each camera view."

---

## [2:50–3:00] Conclusion (10 seconds)

**SLIDE: Conclusion with key takeaways**

> "In summary, this project shows that a practical queue monitoring system can be built from established components — YOLOv8 for detection and SORT for tracking. Future work could add DeepSORT for better occlusion handling and automatic ROI detection. Thank you."

---

## Production Notes

- **Slides needed:** 5 slides (title, pipeline diagram, plots, equations, conclusion)
- **Screen recording:** ~55 seconds of the system running on video
- **Total runtime target:** 2:50–3:00
- **Recommended software:** OBS Studio for screen recording, any slide tool for overlays
