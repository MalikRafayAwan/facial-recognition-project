# FaceLens AI

Facial recognition workspace using the V3 FaceNet model and FastAPI.

## Run locally

From the project root, with Python and the project's dependencies installed:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8003
```

Open http://127.0.0.1:8003/app/ . API documentation is at http://127.0.0.1:8003/docs .

## Face detection

Uploads, camera frames, and enrollment use the same [OpenCV YuNet detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Its March 2023 ONNX weights and [MIT license](models/yunet-LICENSE) are included in `models/`. The detector runs locally and was tested with OpenCV 4.14.0.

The detector filters weak candidates and suppresses overlapping boxes before counting faces. It maps accepted boxes back to the original photo for the FaceNet crops. Enrollment rejects photos with zero or multiple detections. If a photo is flagged, check the full frame for other faces, including faces on posters or screens.

## Gallery storage

In **Enroll Person**, enter the person's name with their permission. Upload one or more photos or select **Capture 10 photos** and allow camera access. After a three-second countdown, the app captures ten photos automatically and closes the camera. Cancelling discards only the unfinished capture.

Each photo must contain exactly one face. Use the camera icon beside a numbered photo to retake it, or select **Replace** to upload a different image. Select **Enroll person** to save the reviewed photos. Reusing a name adds photos to that profile. The gallery retains photos and recognition embeddings across server restarts.

Photos and embeddings are stored locally in `data/gallery.sqlite3`, which is excluded from Git. Back up this file to preserve the gallery. The previous in-memory gallery cannot be recovered after its server process has exited. The recognition backend reads current gallery embeddings for each scan.

Use the red trash icon on a gallery card to delete all photos and recognition data for that person. To remove just one photo, choose **View saved photos** and then **Delete photo**. Both actions require confirmation. Deleting the last photo removes the person from recognition.

This local application has no authentication. Keep it bound to localhost and protect the database because it contains biometric data.

## Live match scores

The live panel reads the nearest normalized gallery centroid's Euclidean distance from the image API. Smaller values indicate closer embeddings. The server uses the full-precision identification threshold in the model configuration to accept a name. Displayed distances are rounded. Response time includes the API round trip.

The confidence field is the estimated probability that the nearest gallery identity is correct under an LFW reference distribution. It applies even when the threshold rejects that candidate. It does not quantify the probability of being unknown, camera distance, liveness or face detection quality. An empty gallery, more than 128 identities or a missing or mismatched calibration file yields a null confidence.

Run `python -m scripts.calibrate_live` to regenerate `models/v3/live_calibration.json` with the full local scikit-learn LFW cache. The script uses the same detector and embedding pipeline as the API. It fits logistic curves on 219 validation identities, using up to three enrollment photos per profile, 40 repeated draws and equal numbers of enrolled and unenrolled queries. The server interpolates log odds over log gallery size. The evaluation used 220 separate test identities. Across the eight tested sizes, 10-bin expected calibration error ranged from 2.1 to 3.3 percentage points. Webcam conditions and enrollment frequencies can differ substantially. These results describe the reference experiment only.

Run `python -m unittest discover -s tests -v` for API and calibration checks using a temporary database.
