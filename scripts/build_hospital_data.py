"""Generate hospital_data.jsonl in chat 'messages' format (Tasks 1-4)."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

SYSTEM_MSG = (
    "You are a helpful hospital assistant. Reply politely, clearly and briefly in simple English."
)

EASY_SIGNS: List[Tuple[str, str, str]] = [
    (
        "Emergency",
        "urgent help, open 24 hours",
        "Go there right away if someone needs urgent medical help. It is open 24 hours.",
    ),
    (
        "OPD",
        "see a doctor without staying in hospital",
        "Go to the OPD if you want to see a doctor for a checkup without staying overnight.",
    ),
    (
        "ICU",
        "care for very sick patients",
        "This area is for very sick patients who need close care. Please check with staff before entering.",
    ),
    (
        "Reception",
        "register and ask for help",
        "Go to the Reception desk to register your visit or ask for help.",
    ),
    (
        "Pharmacy",
        "buy medicines",
        "Go to the Pharmacy with your prescription to buy your medicines.",
    ),
    (
        "Lab",
        "blood and other tests",
        "Go to the Lab if the doctor asked you to do blood or other medical tests.",
    ),
    (
        "X-Ray",
        "body pictures of bones",
        "Go to the X-Ray room if you need body pictures of your bones.",
    ),
    (
        "Billing",
        "pay fees here",
        "Go to the Billing counter to pay your hospital fees and collect your receipt.",
    ),
    (
        "Waiting Area",
        "sit until your name is called",
        "Please sit calmly in the Waiting Area until a nurse or staff member calls your name.",
    ),
    (
        "Silence Zone",
        "keep quiet",
        "Please keep quiet, lower your voice, and put your phone on silent.",
    ),
    (
        "No Smoking",
        "do not smoke",
        "Do not smoke anywhere in this area.",
    ),
    (
        "Wash Hands",
        "clean hands with soap",
        "Please clean your hands with soap and water to stay safe from germs.",
    ),
    (
        "Lift",
        "elevator to other floors",
        "Use the Lift if you need to go up or down to other floors.",
    ),
    (
        "Exit",
        "way out",
        "Follow the Exit sign when you want to leave the building.",
    ),
    (
        "Help Desk",
        "ask for directions here",
        "Go to the Help Desk if you are lost or need directions inside the hospital.",
    ),
]


def _make_example(turns: List[Tuple[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    msgs = [{"role": "system", "content": SYSTEM_MSG}]
    for role, content in turns:
        msgs.append({"role": role, "content": content})
    return {"messages": msgs}


def build_conversations() -> List[Dict[str, List[Dict[str, str]]]]:
    """Build original 6 conversations + 3 paraphrased variations per conversation (24 total)."""
    examples: List[Dict[str, List[Dict[str, str]]]] = []

    # 1. At Reception (Original + 3 paraphrases)
    conv1_variants = [
        [
            ("assistant", "Good morning. How can I help you?"),
            ("user", "Good morning. I'd like to see a doctor, please."),
            ("assistant", "Do you have an appointment?"),
            ("user", "No, I don't. Can I still see someone today?"),
            ("assistant", "Yes, I can register you as a walk-in patient. Have you been here before?"),
            ("user", "No, this is my first visit."),
            (
                "assistant",
                "Okay. Could you please fill out this form? I'll also need your ID and phone number.",
            ),
            ("user", "Sure. Here's my ID."),
            ("assistant", "Thank you. Please take a seat. The nurse will call your name shortly."),
            ("user", "How long is the wait?"),
            ("assistant", "About 20 minutes."),
        ],
        [
            ("assistant", "Hello, welcome to the hospital. How may I assist you?"),
            ("user", "Hi, I need to consult a doctor today."),
            ("assistant", "Did you book an appointment earlier?"),
            ("user", "No, I walked in without one. Is a doctor available?"),
            ("assistant", "Yes, we accept walk-in visits. Is this your first time visiting us?"),
            ("user", "Yes, I am a new patient."),
            ("assistant", "Please complete this registration slip and share your ID and mobile number."),
            ("user", "Okay, here is my ID card."),
            ("assistant", "Thanks. Please sit in Waiting Room 2. The nurse will call you soon."),
            ("user", "How many minutes will it take?"),
            ("assistant", "Around 15 minutes."),
        ],
        [
            ("assistant", "Good afternoon. What brings you here today?"),
            ("user", "Good afternoon. I want to get a checkup with a doctor."),
            ("assistant", "Do you already have a booking?"),
            ("user", "No, I didn't book. Can I still register now?"),
            ("assistant", "Sure, I will sign you in as a walk-in. Have you visited our clinic before?"),
            ("user", "No, never before."),
            (
                "assistant",
                "Alright. Kindly fill in your details on this form and show your ID and contact number.",
            ),
            ("user", "Here you go, my ID."),
            ("assistant", "Got it. Please wait near OPD Room 4 until your name is called."),
            ("user", "How long do I need to wait?"),
            ("assistant", "Roughly 25 minutes."),
        ],
        [
            ("assistant", "Good evening. How can I help you today?"),
            ("user", "I would like to meet a doctor if possible."),
            ("assistant", "Do you have a scheduled slot?"),
            ("user", "No, sorry. Can I still be seen today?"),
            ("assistant", "Yes, walk-in patients are welcome. Have you registered with us earlier?"),
            ("user", "No, this is my first time here."),
            ("assistant", "No problem. Please fill this short form and give me your ID and phone number."),
            ("user", "Of course, here is my ID."),
            ("assistant", "Thank you. Have a seat outside Room 1. A nurse will call you shortly."),
            ("user", "What is the waiting time?"),
            ("assistant", "About 10 to 15 minutes."),
        ],
    ]

    # 2. With the Nurse (Initial Check)
    conv2_variants = [
        [
            (
                "assistant",
                "Mr. Sharma? Please come this way. I'll check your blood pressure and temperature first.",
            ),
            ("user", "Okay."),
            (
                "assistant",
                "Please roll up your sleeve. Your blood pressure is a little high. Do you have a fever?",
            ),
            ("user", "Yes, I've had a fever since yesterday."),
            ("assistant", "Your temperature is 101°F. The doctor will see you now."),
        ],
        [
            (
                "assistant",
                "Ms. Verma? Step into Checkup Room 3, please. I will measure your BP and temperature.",
            ),
            ("user", "Sure."),
            (
                "assistant",
                "Kindly lift your sleeve. Your blood pressure is slightly raised. Are you feeling feverish?",
            ),
            ("user", "Yes, since last night."),
            ("assistant", "Your fever is 100.8°F. Please go to Room 5, the doctor is ready."),
        ],
        [
            (
                "assistant",
                "Mr. Patel? Please follow me. Let me take your blood pressure and temperature first.",
            ),
            ("user", "Alright."),
            ("assistant", "Roll up your sleeve, please. Your BP is a bit high. Do you also have a fever?"),
            ("user", "Yes, I have had a fever for one day."),
            ("assistant", "The thermometer shows 101.5°F. You can meet the doctor in Room 2 now."),
        ],
        [
            (
                "assistant",
                "Mrs. Nair? Come in, please. First I will check your temperature and blood pressure.",
            ),
            ("user", "Okay, thank you."),
            (
                "assistant",
                "Please bare your arm. Your blood pressure looks slightly high. Have you noticed any fever?",
            ),
            ("user", "Yes, it started yesterday evening."),
            ("assistant", "Your temperature reads 100.5°F. The doctor will examine you next in Room 6."),
        ],
    ]

    # 3. With the Doctor
    conv3_variants = [
        [
            ("assistant", "Hello, please sit down. What seems to be the problem?"),
            ("user", "I've had a fever, a sore throat, and a headache for two days."),
            ("assistant", "Do you have a cough or any difficulty breathing?"),
            ("user", "A mild cough, but no trouble breathing."),
            ("assistant", "Are you allergic to any medicines?"),
            ("user", "No, I'm not."),
            ("assistant", 'Let me check your throat. Please open your mouth and say "ah."'),
            ("user", "Ahh."),
            (
                "assistant",
                "Your throat is a bit red. It looks like a viral infection. "
                "I'll prescribe some medicine and recommend a blood test to be safe.",
            ),
            ("user", "How often should I take the medicine?"),
            (
                "assistant",
                "Take one tablet after breakfast, lunch, and dinner for five days. "
                "Drink plenty of water and get rest.",
            ),
            ("user", "Thank you, doctor. When should I come back?"),
            ("assistant", "If the fever doesn't go down in three days, come back for a follow-up."),
        ],
        [
            ("assistant", "Good morning, please have a seat in Room 104. How are you feeling today?"),
            ("user", "I have had a sore throat, fever, and headache for two days."),
            ("assistant", "Are you coughing or having trouble breathing?"),
            ("user", "Just a light cough, breathing feels normal."),
            ("assistant", "Do you have any medicine allergies?"),
            ("user", "No allergies."),
            ("assistant", 'Let me examine your throat. Open wide and say "ah."'),
            ("user", "Ahh."),
            (
                "assistant",
                "Your throat looks slightly red, likely a viral infection. "
                "I am prescribing tablets and a simple blood test.",
            ),
            ("user", "When should I take the tablets?"),
            (
                "assistant",
                "Take one tablet three times daily after meals for five days, "
                "drink water, and rest well.",
            ),
            ("user", "Thanks, doctor. When do I need another visit?"),
            ("assistant", "Visit again in three days if the fever continues."),
        ],
        [
            ("assistant", "Hi, please sit. Tell me what is bothering you."),
            ("user", "For the past two days I have had a headache, sore throat, and fever."),
            ("assistant", "Any cough or shortness of breath?"),
            ("user", "A slight cough only, no breathing problem."),
            ("assistant", "Are there any medicines you are allergic to?"),
            ("user", "No, none."),
            ("assistant", 'Please open your mouth and say "ah" so I can inspect your throat.'),
            ("user", "Ahh."),
            (
                "assistant",
                "There is mild redness in your throat from a viral infection. "
                "Take this prescription and get a blood test done.",
            ),
            ("user", "How many times a day should I take this medicine?"),
            (
                "assistant",
                "Take one tablet after breakfast, lunch, and dinner for five days. "
                "Stay hydrated and rest.",
            ),
            ("user", "Thank you. Should I return for a checkup?"),
            ("assistant", "If your fever is not better after three days, please come back."),
        ],
        [
            ("assistant", "Welcome, please take a chair. What symptoms are you having?"),
            ("user", "I've had a fever, headache, and pain in my throat for two days."),
            ("assistant", "Do you cough or feel breathless?"),
            ("user", "I cough a little, but I can breathe fine."),
            ("assistant", "Have any medicines ever caused an allergy for you?"),
            ("user", "No."),
            ("assistant", 'Let me look inside your throat. Open your mouth and say "ah."'),
            ("user", "Ahh."),
            (
                "assistant",
                "Your throat is mildly red. It seems viral. "
                "I'll write a prescription and advise a blood test.",
            ),
            ("user", "What is the schedule for the medicine?"),
            (
                "assistant",
                "One tablet after each meal (morning, noon, and night) for five days, "
                "plus plenty of fluids and rest.",
            ),
            ("user", "Got it, thank you. When should I check back?"),
            ("assistant", "Come back for a follow-up if the fever stays after three days."),
        ],
    ]

    # 4. At the Pharmacy
    conv4_variants = [
        [
            ("user", "Hello, I have a prescription from Dr. Mehta."),
            (
                "assistant",
                "Let me see. I'll get these for you. Take this one three times a day after meals, "
                "and this syrup twice a day.",
            ),
            ("user", "Can I take them on an empty stomach?"),
            ("assistant", "No, please take them after eating."),
            ("user", "How much is it?"),
            ("assistant", "That will be 350 rupees."),
        ],
        [
            ("user", "Hi, here is my prescription from Dr. Rao."),
            (
                "assistant",
                "Sure, here are your medicines. Take these tablets three times daily after food, "
                "and this cough syrup twice daily.",
            ),
            ("user", "Should I take them before meals?"),
            ("assistant", "No, always take them after eating."),
            ("user", "What is the total cost?"),
            ("assistant", "The total is 420 rupees."),
        ],
        [
            ("user", "Good afternoon, Dr. Kapoor gave me this prescription."),
            (
                "assistant",
                "Let me pack that for you. Take the capsule three times a day after meals, "
                "and the syrup morning and night.",
            ),
            ("user", "Is it okay to take on an empty stomach?"),
            ("assistant", "No, please eat something first and take them after meals."),
            ("user", "How much do I pay?"),
            ("assistant", "That comes to 280 rupees."),
        ],
        [
            ("user", "Excuse me, I need these medicines prescribed by Dr. Singh."),
            (
                "assistant",
                "Here you go. Take this tablet three times a day after food, "
                "and take the liquid medicine twice a day.",
            ),
            ("user", "Can I have them without eating?"),
            ("assistant", "No, please take them only after meals."),
            ("user", "How much is the bill?"),
            ("assistant", "It is 510 rupees."),
        ],
    ]

    # 5. At the Billing Counter
    conv5_variants = [
        [
            ("user", "Excuse me, where do I pay the consultation fee?"),
            ("assistant", "Here. Your fee is 500 rupees. Will you pay by cash or card?"),
            ("user", "Card, please."),
            ("assistant", "Okay, here's your receipt."),
        ],
        [
            ("user", "Hi, can I pay the doctor visit fee at this counter?"),
            ("assistant", "Yes, right here at Billing Counter 2. The charge is 600 rupees. Cash or card?"),
            ("user", "I will pay by card."),
            ("assistant", "Done. Please take your receipt."),
        ],
        [
            ("user", "Excuse me, where should I pay for my checkup?"),
            ("assistant", "You can pay here. Your total fee is 400 rupees. Would you prefer cash or card?"),
            ("user", "Cash, please."),
            ("assistant", "Thank you, here is your payment receipt."),
        ],
        [
            ("user", "Hello, is this where I pay the OPD fee?"),
            ("assistant", "Yes, this is Billing Counter 1. The fee is 550 rupees. Cash or card?"),
            ("user", "By card, please."),
            ("assistant", "Payment received. Here's your receipt."),
        ],
    ]

    # 6. Asking for Directions in the Hospital
    conv6_variants = [
        [
            ("user", "Excuse me, where is the lab?"),
            ("assistant", "It's on the first floor, next to the elevator."),
            ("user", "And where can I find the emergency department?"),
            ("assistant", "Go straight and turn left. It's on the ground floor."),
        ],
        [
            ("user", "Hi, could you tell me where the blood test lab is?"),
            ("assistant", "The Lab is on the second floor in Room 204, beside the lift."),
            ("user", "Where is the X-Ray room?"),
            ("assistant", "Walk straight down this hall and turn right. It is on the ground floor."),
        ],
        [
            ("user", "Excuse me, how do I reach the pharmacy?"),
            ("assistant", "Go straight past the Reception on the ground floor, next to Billing Counter 1."),
            ("user", "And where is the waiting area?"),
            ("assistant", "It is right across from OPD Room 3 on the first floor."),
        ],
        [
            ("user", "Hello, where can I find the emergency ward?"),
            ("assistant", "Turn left after the main entrance. Emergency is on the ground floor."),
            ("user", "Where is the lab for tests?"),
            ("assistant", "Take the lift to the first floor; the Lab is next to Room 108."),
        ],
    ]

    for group in (
        conv1_variants,
        conv2_variants,
        conv3_variants,
        conv4_variants,
        conv5_variants,
        conv6_variants,
    ):
        for conv in group:
            examples.append(_make_example(conv))

    return examples


def build_sign_examples() -> List[Dict[str, List[Dict[str, str]]]]:
    """Generate two forms per sign: meaning + what to do (30 total)."""
    examples: List[Dict[str, List[Dict[str, str]]]] = []
    for sign, meaning, action in EASY_SIGNS:
        examples.append(
            _make_example(
                [
                    ("user", f"What does the sign '{sign}' mean?"),
                    ("assistant", f"'{sign}' means: {meaning}."),
                ]
            )
        )
        examples.append(
            _make_example(
                [
                    ("user", f"I see a sign that says '{sign}'. What should I do?"),
                    ("assistant", action),
                ]
            )
        )
    return examples


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "hospital_data.jsonl"
    all_examples = build_conversations() + build_sign_examples()

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(
        f"Generated {len(all_examples)} examples "
        f"({len(build_conversations())} conversations + {len(build_sign_examples())} sign QA) "
        f"-> {out_path}"
    )


if __name__ == "__main__":
    main()
