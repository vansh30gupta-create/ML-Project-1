"""Measure synthesis speed of a released model on this machine (shipped as `python -m indic_tiny_tts.latency`).

    python -m tts.latency --model FOLDER_OR_REPO [--device cpu|cuda|mps] [--threads N] [--texts FILE] [--repeat 1]
    python -m tts.latency --backend onnx --model FOLDER_OR_REPO [--threads N] ...   (torch-free ONNX runtime)

Method (same as the CPU benchmark `tts.bench.run`): one warm-up sentence, then every sentence once (x --repeat);
real-time factor (RTF) = total synthesis time / total audio duration (text normalisation + acoustic model +
vocoder; lower is faster; 0.1 = 10 s of speech in 1 s). Also reports the median per-sentence latency.
--texts: a .txt (one sentence per line) or .jsonl (field "text"; rows with a "lang" field are filtered to the
model's language). Default: the built-in held-out sentences of the language (SENTENCES). Prints one JSON object.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path


SENTENCES = {"hi": [
    "नमस्ते, आप कैसे हैं?",
    "आज मौसम बहुत सुहाना है।",
    "कृपया अगले स्टेशन पर उतरने के लिए तैयार रहें।",
    "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं।",
    "मुझे सुबह जल्दी उठकर पार्क में टहलना बहुत पसंद है, क्योंकि उस समय हवा ताज़ी होती है।",
    "इस किताब में बच्चों के लिए कई रोचक कहानियाँ हैं, जिन्हें पढ़कर वे बहुत कुछ सीख सकते हैं।",
    "डॉक्टर ने कहा कि रोज़ थोड़ा व्यायाम करने से स्वास्थ्य अच्छा रहता है।",
    "हमारी ट्रेन शाम सात बजे दिल्ली से निकलेगी और सुबह मुंबई पहुँचेगी।",
],
 "ta": [  # Rasa test-split sentences (AI4Bharat, CC-BY-4.0), never trained on
    "இல்லங்க, தேங்க் யூ.",
    "ஆனா, என் அக்கவுண்ட்ல இருந்து பணம் டெபிட் ஆயிடுச்சு.",
    "சரிங்க, கண்டிப்பா.",
    "இண்டியா போஸ்ட் பேமெண்ட் வங்கி, சேமிப்புக் கணக்கு, நடப்புக் கணக்கு, பணப் பரிமாற்றம், நேரடி ரொக்க மானியம் மற்றும் வர்த்தகப் பரிவர்த்தனைகளுக்குப் பணம் செலுத்தும் வசதிகளை வாடிக்கையாளர்களுக்கு வழங்க உள்ளது.",
    "இருள் அரசன் ஊசா டோசா உரு ஸங்கா என்பது மஹோ சென்டாய் மஜிரேஞ்சர் தொடரின் ஆறாம் பாகம் ஆகும்.",
    "அங்க வாழ்றவங்களோட நெலமையை யோசிச்சு பாத்தேன், பாவம் அது ரொம்ப கஷ்டம் தான், இல்லையா!",
    "திருமலை நாயக்கர் மஹால்",
    "\"இது என்ன ஆயுதம்?",
 ],
 "bn": [  # Rasa test-split sentences (AI4Bharat, CC-BY-4.0), never trained on
    "এই কথায় প্রমোদ তাহার বিবাহের অনিচ্ছার কারণ বুঝিলেন, তাহার সেই বিষাদার্দ্র স্বরে তাহার হৃদয়ের গভীর যাতনাও অনুভব করিতে পারিলেন।",
    "লক্ষণগুলি অন্যান্য অনেক জ্বরজনিত রোগের মতোই, তবে পেশীর ব্যথা এবং রাত্রিকালীন ঘাম বেশি হয়।",
    "আজ তোকে পায়ে ধরে সাধাব তবে হবে।",
    "আমি কি অ্যামাজন পের মাধ্যমে ডি.সি.বি ব্যাঙ্কে আমার স্বর্ণ ঋণের শোধ দিতে পারি?",
    "-দারুণ তো!",
    "মেটাভার্সের আবেদন ঠিক যেন ধরতে পারছেন না টাইম ম্যাগাজিনের ‘পারসন অফ দ্য ইয়ার’; আর ‘ওয়েব তিন’ তার মতে বাস্তবতা নয়, শ্রেফ ‘বাজারজাতকরণ কৌশল’",
    "আমায় কি আজ আমার স্লিকার পরতে হবে?",
    "ধৈর্য ধরার জন্য ধন্যবাদ।",
 ],
 "te": [  # Rasa test-split sentences (AI4Bharat, CC-BY-4.0), never trained on
    "ముఖ్యమంత్రి కార్యాలయం జారీ చేసిన ప్రకటన ప్రకారం, ముఖ్యమంత్రి సహా, ప్రజా ప్రతినిధుల వేతనాల్లో డబ్బై ఐదు శాతం కోత విధించాలని నిర్ణయించారు.",
    "తిరుమల తిరుపతి దేవస్థానం హిందూ ధర్మప్రచార్ పరిషత్ ఆధ్వర్యంలో శుభప్రధం కార్యక్రమంలో భాగంగా ఈనెల ఇరవై ఐదువ తేదీనుంచి జూన్ ఒకటవ తేదీ వరకు శిక్షణా తరగతులు నిర్వహించనున్నారు.",
    "లండన్ లోని ప్రసిద్ధ ఎబీ రోడ్ స్టూడియోస్ లో జాతీయ గీతాన్ని వినిపించినందుకుగాను శ్రీ రికీ కేజ్ నుప్రశంసించిన ప్రధాన మంత్రి",
    "ఆగండాగం \" డంటూ ముసలి పెద్దలు రెండు ముఠాల మధ్యకీ వచ్చారు.",
    "సింజీన్ ఇంటర్నేషనల్ లిమిటెడ్",
    "ఉపాధ్యాయులను కూడా చాలా తరచుగా సహాయం కోసం అడుగుతూ ఉండాలి.",
    "జొమాటో లిమిటెడ్",
    "కాలి ఉత్తరాఖండ్",
 ],
 "ml": [  # Rasa test-split sentences (AI4Bharat, CC-BY-4.0), never trained on
    "വായ്പകൾക്കും സ്ഥിരനിക്ഷേപങ്ങൾക്കും ആകർഷകമായ പലിശ നിരക്കുകൾ ബാങ്ക് വാഗ്ദാനം ചെയ്യുന്നതിലേക്ക് ഇത് നയിച്ചേക്കാം.",
    "അമ്പോ, കഴിവ് തന്നെ.",
    "ഐ എസ് ജി ഇ സി ഹെവി എൻജിനീയറിങ് എൽടിഡി",
    "റൂം നമ്പർ ഉണ്ടാവൂല, പക്ഷേ മാഡത്തിൻ്റെ ഓഫീസ് ഡെസ്കിൽ ഒരു വലിയ ഖാൻ ചിഹ്നം കൊത്തിവെച്ചിട്ടുണ്ടാവും.",
    "എൻ്റെ തമിഴ്നാട് മെർക്കന്റെയ്ൽ ബാങ്ക് അക്കൗണ്ടിൽ നിന്ന് എൻ്റെ കർണാടക ബാങ്ക് അക്കൗണ്ടിലേക്ക് എനിക്ക് ട്രാൻസ്ഫർ ചെയ്യാൻ കഴിയുന്ന പരമാവധി തുക എത്രയാണ്?",
    "കൊൽക്കത്ത",
    "അവൻ ഗെയിമുകൾ കളിക്കാത്തപ്പോൾ, അവൻ സാധാരണയായി ചില പാടുന്ന റിയാലിറ്റി ഷോകളുടെ വീഡിയോകൾ കാണാറുണ്ട്.",
    "കസേര",
 ],
 "gu": [  # Rasa held-out sentences (AI4Bharat, CC-BY-4.0), never trained on
    "પચીસ નવેમ્બરથી સત્તાવીસ ડિસેમ્બર બે હજાર સુધી, એફઆઇડીઈ વિશ્વ ચેસ ચેમ્પિયનશિપ નવી દિલ્હી, ભારત અને તેહરાન, ઈરાનમાં સો ખેલાડીઓની સિંગલ એલિમિનેશન ટુર્નામેન્ટ હતી.",
    "વધુ સમાચાર કોરોના અંગેના આ સંદેશ બાદ...",
    "સમાચાર વાચક વિરલ રાણા. કોમ્પ્યુટરાઈઝ દેવાભાઈ કે રબારી",
    "બહુ નિખાલસ હૃદયે ત્રણેય જણ વાત કરતાં રહ્યાં.",
    "હેલો, ડોક્ટર જોષી, કૃપયા એક મિનિટ ફોન ચાલુ રાખજો.",
    "સુપ્રભાત, મને કહો, હું આપને કેવી રીતે મદદરૂપ થઇ શકું?",
    "જો કે, તે તપાસવા યોગ્ય છે કે શું લેખકે અભ્યાસ દરમિયાન મંચન પદ્ધતિ આધુનિક કરી છે, અથવા તપાસમાં ચોક્કસ ઉપયોગ માટે સામાન્ય વર્ગીકરણ નિયમોમાં ફેરફાર કર્યો છે.",
    "પ્રથમ ઉપયોગ વખતે વિસ્તરણ અને સંક્ષિપ્તનામોની વિશેષતા એ વાચક માટે સહાયક છે જે પ્રિન્ટ યુગમાં ઉદ્ભવી, પરંતુ તે પ્રિન્ટ અને ઑનલાઇન બંને માધ્યમોમાં સમાન રીતે ઉપયોગી છે.",
 ],
 "pa": [  # Rasa held-out sentences (AI4Bharat, CC-BY-4.0), never trained on
    "ਕਾਨ੍ਹਾ, ਬੰਧਵਗੜ੍ਹ, ਪੇਂਚ, ਪੰਨਾ ਅਤੇ ਸਤਪੁੜਾ ਰਾਸ਼ਟਰੀ ਪਾਰਕਾਂ ਦਾ ਪ੍ਰਬੰਧਨ ਪ੍ਰੋਜੈਕਟ ਚੀਤਾ ਖੇਤਰਾਂ ਵਜੋਂ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।",
    "ਅਦਿੱਤਿਆ ਬਿਰਲਾ ਫੈਸ਼ਨ ਐਂਡ ਰਿਟੇਲ ਐੱਲਟੀਡੀ",
    "ਐੱਸ. ਐਂਡ ਪੀ. ਸੀ.ਐੱਨ.ਐਕਸ. ਪੰਜ ਸੌ ਦੇ ਵੀਹ ਪ੍ਰਤੀਸ਼ਤ ਤੋਂ ਵੱਧ ਸਮੂਹਾਂ ਦੇ ਗੁਜਰਾਤ ਵਿੱਚ ਕਾਰਪੋਰੇਟ ਦਫ਼ਤਰ ਹਨ।",
    "ਭੋਪਾਲ ਜੋਧਪੁਰ ਪੈਸੇਂਜਰ",
    "ਮਨੀਪੁਰ",
    "ਲੱਦਾਖ ਦੇ ਲੋਕਾਂ ਲਈ ਅਮਚੀ ਦਵਾਈ ਦੇ ਬੌਧਿਕ ਸੰਪੱਤੀ ਅਧਿਕਾਰਾਂ ਨੂੰ ਸੁਰੱਖਿਅਤ ਰੱਖਣ ਲਈ ਯਤਨ ਜਾਰੀ ਹਨ।",
    "ਪੰਥ ਪ੍ਰਕਾਸ਼",
    "ਜਬਲਪੁਰ ਅੰਬਿਕਾਪੁਰ ਐਕਸਪ੍ਰੈਸ",
 ],
 "kn": [  # Rasa (AI4Bharat) and LIMMITS 2024 (IISc SPIRE Lab) held-out sentences, CC-BY-4.0, never trained on
    "ಭಾರತವು, ಎರಡು ಸಾವಿರದ ಹತ್ತರಲ್ಲಿ, ದೆಹಲಿಯಲ್ಲಿ, ಒಮ್ಮೆ ಕ್ರೀಡಾಕೂಟವನ್ನು ಆಯೋಜಿಸಿದೆ, .",
    "ಈ ಮಾಹಿತಿಯಿಂದ ನಂಗೆ ತುಂಬಾ ಸಹಾಯ ಆಗತ್ತೆ.",
    "ನಂಗೆ ನೆನ್ಪಿರೋದು ಸರ್ಯಾಗಿದೆ ಅಂತಾದ್ರೆ ಇದ್ನ ಸಾವರದ್ ಒಂಬೈನೂರ ಅರವತ್ತೊಂದರಲ್ಲಿ ಶುರು ಮಾಡಿದ್ದು.",
    "ಪುರೋಹಿತ್ರು ಸಾಮಾನ್ಯವಾಗಿ ಬಿಳಿ ಬಟ್ಟೆ ಹಾಕೊಂಡು, ತಮ್ಮ ಭುಜದ ಸುತ್ತ ಮೆತ್ತಗಿರೊ ಚೌಕದಂಥ ಚಿಕ್ಕ ಬಟ್ಟೆ ಸುತ್ಕೊಂಡಿರ್ತಾರೆ.",
    "ನೀವು ಚಿಂತೆ ಮಾಡೋಷ್ಟೇನಿಲ್ಲ.",
    "ನಾಗ್ಪುರ–ಜಬಲ್ಪುರ ಎಕ್ಸ್‌ಪ್ರೆಸ್",
    "ಸರೋಜಿನಿ ಮಾರ್ಕೆಟ್ ಆಸ್ಪಾಸ್ನಲ್ಲಿರೋ ಥಾಯ್ ಟೇಕವೇಗಳನ್ನ ಪಟ್ಟಿ ಮಾಡು",
    "ಪ್ರತಿ ಸೈಟ್ಗೆ ಹೋಗಿ ಮತ್ತು ನಿಮ್ಮ ವ್ಯಾಪಾರ ಇಮೇಲ್ ಅನ್ನು ಬಳಸಿಕೊಂಡು ಖಾತೆಗೆ ಸೈನ್ ಅಪ್ ಮಾಡಿ.",
 ],
 "mr": [  # Rasa (AI4Bharat) and LIMMITS 2024 (IISc SPIRE Lab) held-out sentences, CC-BY-4.0, never trained on
    "मुंबई सीएसटी अमृतसर एक्स्प्रेस",
    "ताग",
    "बी",
    "नेत्रावती एक्स्प्रेस",
    "मातीचा गारा पडलेला नाही.",
    "अध्यक्षस्थानी शिरोळच्या दत्त सहकारी साखर कारखान्याचे अध्यक्ष अप्पासाहेब ऊर्फ सा.",
    "गोरखपूर आनंद विहार टर्मिनल हमसफर एक्स्प्रेस व्हाया बार्हणी",
    "काली सिंध",
 ],
 "as": [  # Rasa held-out sentences (AI4Bharat, CC-BY-4.0), never trained on
    "সোনকালেই পঠিয়াই আছো।",
    "নাই, ই কিন্তু বহুত নিৰ্দিষ্ট ৰূপতে আছে।",
    "ড০ চাব্ৰি চৈদম, পেলেস্তাইনৰ শিক্ষা আৰু উচ্চশিক্ষা দপ্তৰৰ মন্ত্ৰী",
    "তেনেহ'লে কেতিয়া পোৱা যাব?",
    "আমাক নিশ্চয়কৈ কিবা এটা পৰিৱর্তনৰ প্রয়োজন।",
    "সেইবাৰ মই দ্বিতীয় স্থান লাভ কৰিছিলোঁ।",
    "হয়, অনুগ্ৰহ কৰি কোৱাচোন মই তোমাক কেনেদৰে সহায় কৰিব পাৰোঁ?",
    "ব্যক্তিগত বজাৰ কৰোঁতা হ'বলৈ তোমাক এখন প্ৰমাণপত্ৰৰ প্ৰয়োজন নাই, কিন্তু এখন ৰেজ্যুমে থাকিলে ই সৌষ্ঠৱ বৃদ্ধি কৰিব আৰু তোমাৰ কামৰ বিশ্বাসযোগ্যতা বঢ়াব।",
 ],
 "or": [  # Rasa held-out sentences (AI4Bharat, CC-BY-4.0), never trained on
    "ପାଣ୍ଡବ୍‌କଡ଼ା ପ୍ରପାତ, ନବି ମୁମ୍ବାଇର ଉପକଣ୍ଠ ଖାର୍‌ଘର୍ ରେ ଅବସ୍ଥିତ ଏକ ଜଳପ୍ରପାତ ।",
    "ମୁଁ ଯାହା ଲକ୍ଷ୍ୟ କଲି, ଆପଣଙ୍କ ବନ୍ଧୁଙ୍କ ମୁହଁରେ, ଖୁସି ଦେଖାଯାଉ ନଥିଲା ।",
    "ପ୍ରଣବ ମୁଖାର୍ଜୀ",
    "ସମସ୍ତ ଆବଶ୍ୟକୀୟ ଦସ୍ତାବେଜ ଗୁଡ଼ିକ ସଂଲଗ୍ନ ହୋଇଛି ଏବଂ ସଠିକ୍ ଫର୍ମାଟରେ ଅଛି ନା ନାହିଁ ଯାଞ୍ଚ କରନ୍ତୁ ।",
    "ଏହି କ୍ଲବ୍ଗୁଡ଼ିକରେ ଭାଗ ନେଲେ ତୁମେ ନିଜକୁ ଶାନ୍ତ ରଖିବ, ଏବଂ ଏହା କୌଣସି କ୍ରେଡିଟ୍ ସହ ତୁଳନୀୟ ନୁହେଁ।",
    "କୋଭିଡ୍ ହସ୍‌ପିଟାଲ୍‌ରେ ମକ୍‌ଡ୍ରିଲ୍‌",
    "ଗୁୱାହାଟି ଆନନ୍ଦ ବିହାର ଟର୍ମିନାଲ ନର୍ଥ ଇଷ୍ଟ ଏକ୍ସପ୍ରେସ",
    "ସେଠାରେ କ'ଣ ଏମିତି ଆକର୍ଷଣୀୟ କଥା ଅଛି କି?",
 ],
 "en": [  # LIMMITS 2024 English held-out sentences (SYSPIN, CC-BY-4.0), never trained on
    "Belying hopes of an early revival, India's economic report card has deteriorated again, the latest update to the Mint Macro Tracker shows",
    "John Legend, Andrew Lloyd Webber and Tim Rice become EGOT winners",
    "And if you're still not convinced, for a guaranteed feelgood moment try this lovely breakfast muffin, with or without Golden Turmeric Latte",
    "Honey Trehan, who has produced Sleepwalkers, told the tabloid, As a content producer, it was a great subject for us to take forward",
    "The Kiwi Stone Mason, Michael Brown, talks about his tie up with a Varanasi statue maker to make images of international celebrities starting with Princess Di",
    "Onion prices are giving competition to petrol prices, said Tara Rana, a resident of Sarojini Nagar",
    "Farmer Naresh complained that the previous dispensation did nothing to tackle the problem of filth in his area, resulting in a mosquito menace",
    "Water from the Darpana Theertha river, a tributary of Kumaradhara, has entered farmlands",
 ],
}  # built-in sets; other languages: pass --texts


def load_texts(path: str | None, lang: str, n: int | None) -> list[str]:
    if not path:
        if lang not in SENTENCES:
            raise SystemExit(f"no built-in sentences for {lang!r}; pass --texts FILE")
        texts = list(SENTENCES[lang])
    elif path.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        texts = [r["text"] for r in rows if r.get("lang", lang) == lang]
    else:
        texts = [line.strip() for line in open(path, encoding="utf-8") if line.strip()]
    return texts[:n] if n else texts


def device_name(dev) -> str:
    if dev.type == "cuda":
        import torch

        return torch.cuda.get_device_name(dev)
    if dev.type == "mps":
        return f"Apple GPU (mps) on {platform.machine()}"
    proc = platform.processor() or platform.machine()
    try:
        if platform.system() == "Darwin":
            import subprocess

            proc = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip() or proc
        elif Path("/proc/cpuinfo").exists():
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    proc = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return f"{proc} ({os.cpu_count()} logical cores)"


def measure(tts, texts: list[str], voice: str | None = None, repeat: int = 1) -> dict:
    """tts: TinyTTS or TinyTTSOnnx."""
    cuda = getattr(getattr(tts, "device", None), "type", "cpu") == "cuda"
    tts.synthesize(texts[0], voice=voice, seed=0)  # warm-up (allocations, kernel selection)
    lat, audio = [], []
    for _ in range(repeat):
        for k, t in enumerate(texts):
            t0 = time.perf_counter()
            wav = tts.synthesize(t, voice=voice, seed=k)
            if cuda:
                import torch

                torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
            audio.append(len(wav) / tts.sample_rate)
    return {"n": len(lat), "rtf": sum(lat) / sum(audio), "median_latency_s": statistics.median(lat),
            "median_audio_s": statistics.median(audio), "total_audio_s": sum(audio)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("torch", "onnx"), default="torch",
                    help="torch: TinyTTS (model.safetensors); onnx: TinyTTSOnnx (onnx/*.onnx, CPU, no torch)")
    ap.add_argument("--model", default=None, help="HF repo id or local folder (default: this package's model)")
    ap.add_argument("--device", default=None, help="torch backend only")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads (default: torch's / onnxruntime's choice)")
    ap.add_argument("--texts", default=None)
    ap.add_argument("--n", type=int, default=None, help="use the first N texts")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default=None, help="also write the JSON here")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    if a.backend == "onnx":
        import onnxruntime as ort

        from indic_tiny_tts.export.onnx_infer import DEFAULT_REPO, TinyTTSOnnx

        tts = TinyTTSOnnx.from_pretrained(a.model or DEFAULT_REPO, threads=a.threads)
        load_s = time.perf_counter() - t0
        cpu = type("dev", (), {"type": "cpu"})()
        head = {"backend": "onnx", "device": "cpu", "device_name": device_name(cpu),
                "threads": a.threads or "onnxruntime default", "onnxruntime": ort.__version__}
    else:
        import torch

        from indic_tiny_tts.infer import DEFAULT_REPO, TinyTTS

        tts = TinyTTS.from_pretrained(a.model or DEFAULT_REPO, device=a.device, threads=a.threads)
        load_s = time.perf_counter() - t0
        head = {"backend": "torch", "device": tts.device.type, "device_name": device_name(tts.device),
                "threads": torch.get_num_threads(), "torch": torch.__version__}
    res = {**head, "load_s": round(load_s, 2), **measure(tts, load_texts(a.texts, tts.lang, a.n), a.voice, a.repeat)}
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
