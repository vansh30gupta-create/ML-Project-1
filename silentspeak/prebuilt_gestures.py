"""Wrapper around MediaPipe's prebuilt GestureRecognizer task model."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np


PREBUILT_PHRASE_MAP: Dict[str, Dict[str, Dict[str, str]]] = {
    "Thumb_Up": {
        "en": {
            "General": "Yes / Confirmed.",
            "Hospital": "Yes, I agree / I feel better.",
            "Bank": "Yes, please proceed with this transaction.",
        },
        "hi": {
            "General": "हाँ / पुष्टि हुई।",
            "Hospital": "हाँ, मैं सहमत हूँ / अब बेहतर महसूस कर रहा हूँ।",
            "Bank": "हाँ, कृपया इस लेनदेन को आगे बढ़ाएं।",
        },
    },
    "Thumb_Down": {
        "en": {
            "General": "No / Cancel.",
            "Hospital": "No, I do not feel okay.",
            "Bank": "No, please cancel this request.",
        },
        "hi": {
            "General": "नहीं / रद्द करें।",
            "Hospital": "नहीं, मैं ठीक महसूस नहीं कर रहा हूँ।",
            "Bank": "नहीं, कृपया यह अनुरोध रद्द करें।",
        },
    },
    "Open_Palm": {
        "en": {
            "General": "Stop / Please wait.",
            "Hospital": "Please stop / Give me a moment.",
            "Bank": "Please wait one moment.",
        },
        "hi": {
            "General": "रुकिए / कृपया प्रतीक्षा करें।",
            "Hospital": "कृपया रुकें / मुझे एक मिनट दें।",
            "Bank": "कृपया एक क्षण प्रतीक्षा करें।",
        },
    },
    "Closed_Fist": {
        "en": {
            "General": "Urgent / Need help!",
            "Hospital": "Emergency! I need urgent medical attention.",
            "Bank": "I need immediate assistance at the desk.",
        },
        "hi": {
            "General": "तुरंत मदद चाहिए!",
            "Hospital": "आपातकाल! मुझे तुरंत चिकित्सा सहायता चाहिए।",
            "Bank": "मुझे डेस्क पर तुरंत सहायता चाहिए।",
        },
    },
    "Victory": {
        "en": {
            "General": "Peace / Two.",
            "Hospital": "Two / Everything is fine.",
            "Bank": "Two copies / Okay.",
        },
        "hi": {
            "General": "शांति / दो।",
            "Hospital": "दो / सब ठीक है।",
            "Bank": "दो प्रतियाँ / ठीक है।",
        },
    },
    "Pointing_Up": {
        "en": {
            "General": "Excuse me / Attention please.",
            "Hospital": "Excuse me doctor / nurse, please look here.",
            "Bank": "Excuse me, may I ask one question?",
        },
        "hi": {
            "General": "सुनिए / कृपया ध्यान दें।",
            "Hospital": "सुनिए डॉक्टर/नर्स, कृपया इधर देखें।",
            "Bank": "सुनिए, क्या मैं एक प्रश्न पूछ सकता हूँ?",
        },
    },
    "ILoveYou": {
        "en": {
            "General": "Thank you / Warm regards.",
            "Hospital": "Thank you very much for your care.",
            "Bank": "Thank you for your kind help.",
        },
        "hi": {
            "General": "धन्यवाद / सादर।",
            "Hospital": "आपकी देखभाल के लिए बहुत धन्यवाद।",
            "Bank": "आपकी मदद के लिए धन्यवाद।",
        },
    },
}


@dataclass
class PrebuiltGestureResult:
    gesture: str
    score: float
    phrase: str


class PrebuiltGestureClassifier:
    """Offline MediaPipe GestureRecognizer wrapper for zero-shot common gestures."""

    def __init__(
        self,
        model_path: Path | str,
        min_score: float = 0.60,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Prebuilt GestureRecognizer model not found at {self.model_path}"
            )
        self.min_score = min_score
        self._mp = mp
        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

    def recognize(
        self,
        bgr_frame: np.ndarray,
        domain: str = "General",
        language: str = "en",
        rgb_frame: Optional[np.ndarray] = None,
    ) -> Optional[PrebuiltGestureResult]:
        if self._recognizer is None:
            return None
        from silentspeak.landmarks import pad_to_square_rgb

        rgb = rgb_frame if rgb_frame is not None else cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        sq_rgb, *_ = pad_to_square_rgb(rgb)
        mp_img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(sq_rgb)
        )
        res = self._recognizer.recognize(mp_img)
        if not res.gestures or not res.gestures[0]:
            return None

        top = res.gestures[0][0]
        name = str(top.category_name)
        score = float(top.score)
        if name == "None" or score < self.min_score or name not in PREBUILT_PHRASE_MAP:
            return None

        lang_key = "hi" if language == "hi" else "en"
        domain_map = PREBUILT_PHRASE_MAP[name][lang_key]
        phrase = domain_map.get(domain) or domain_map["General"]
        return PrebuiltGestureResult(gesture=name, score=score, phrase=phrase)

    def close(self) -> None:
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None
