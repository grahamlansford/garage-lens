# Garage Lens

Point your phone at a garage sale and every item gets a circle and a price tag. A faint white circle means it's worth little. A bright red circle means it's worth much more than people usually ask.

Open the site in Safari on your iPhone, tap **Start live scan** and allow the camera. To install it, tap Share, then **Add to Home Screen**. The first visit downloads about 48 MB; after that it works offline.

## How it works (all on the phone, no generative AI)

1. **Find**: SSD-Lite MobileNet v2 (TensorFlow.js, on the GPU) finds where objects are in each camera frame.
2. **Recognize**: each object is cropped and run through Apple's MobileCLIP-S0 image model (ONNX Runtime Web). Its embedding is compared with precomputed text embeddings for the 547 entries in `catalog.txt`, and the closest match wins. In live mode every object is looked at several times and the looks are averaged.
3. **Price**: each catalog entry has a typical garage-sale asking price and resale value. Those are rough estimates for used items in fair condition, not live market data.

Tap any spot to identify something the finder missed. In the close-look card, tap one of the other likely items to correct a wrong guess.

## Files

- `catalog.txt`: the items and prices. Embeddings in `model/catalog.bin` are built from it.
- `model/recognizer.onnx`: MobileCLIP-S0 image encoder, weights stored at half precision (see `model/LICENSE-MobileCLIP.txt`).
- `model/model.json`, `model/weights.txt`: SSD-Lite MobileNet v2 (COCO), float16 weights as base64.
- `vendor/`: TensorFlow.js 4.22.0 and ONNX Runtime Web 1.23.2 (both Apache-2.0 / MIT licensed).
