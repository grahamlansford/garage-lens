# Garage Lens

Point your phone at a garage sale and every item gets a circle and a price tag. A faint white circle means it's worth little. A bright red circle means it's worth much more than people usually ask.

Open the site in Safari on your iPhone, tap **Start live scan** and allow the camera. To install it, tap Share, then **Add to Home Screen**.

- Detection runs on the phone with TensorFlow.js and an SSD-Lite MobileNet v2 model trained on COCO (weights stored as float16 base64 in `model/weights.txt`).
- Prices are estimates for each kind of item, not lookups or readings of price stickers.
- Works offline after the first visit.
