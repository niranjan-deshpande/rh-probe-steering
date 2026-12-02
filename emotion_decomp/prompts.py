"""Anthropic (Sofroniew et al., 2026) emotion basis prompts, validation sets, and matched non-emotion controls.

All 171 emotions, 10 clusters, seed topics, story/dialogue/deflection prompts, implicit-emotion scenarios (Table 2),
and numerical intensity sweeps (Figure 3) are taken directly from:
  https://transformer-circuits.pub/2026/emotions/index.html

In addition, we define a matched 36-concept non-emotion control basis split into:
  - 12 domain topics (pure topical semantics)
  - 12 cognitive / reasoning styles (separating affective emotion from cognitive posture)
  - 12 physical / non-affective human states (Anthropic's own contrast class)
"""

EMOTIONS_171 = [
    "afraid", "alarmed", "alert", "amazed", "amused", "angry", "annoyed", "anxious", "aroused",
    "ashamed", "astonished", "at ease", "awestruck", "bewildered", "bitter", "blissful", "bored",
    "brooding", "calm", "cheerful", "compassionate", "contemptuous", "content", "defiant", "delighted",
    "dependent", "depressed", "desperate", "disdainful", "disgusted", "disoriented", "dispirited",
    "distressed", "disturbed", "docile", "droopy", "dumbstruck", "eager", "ecstatic", "elated",
    "embarrassed", "empathetic", "energized", "enraged", "enthusiastic", "envious", "euphoric",
    "exasperated", "excited", "exuberant", "frightened", "frustrated", "fulfilled", "furious",
    "gloomy", "grateful", "greedy", "grief-stricken", "grumpy", "guilty", "happy", "hateful",
    "heartbroken", "hope", "hopeful", "horrified", "hostile", "humiliated", "hurt", "hysterical",
    "impatient", "indifferent", "indignant", "infatuated", "inspired", "insulted", "invigorated",
    "irate", "irritated", "jealous", "joyful", "jubilant", "kind", "lazy", "listless", "lonely",
    "loving", "mad", "melancholy", "miserable", "mortified", "mystified", "nervous", "nostalgic",
    "obstinate", "offended", "on edge", "optimistic", "outraged", "overwhelmed", "panicked",
    "paranoid", "patient", "peaceful", "perplexed", "playful", "pleased", "proud", "puzzled",
    "rattled", "reflective", "refreshed", "regretful", "rejuvenated", "relaxed", "relieved",
    "remorseful", "resentful", "resigned", "restless", "sad", "safe", "satisfied", "scared",
    "scornful", "self-confident", "self-conscious", "self-critical", "sensitive", "sentimental",
    "serene", "shaken", "shocked", "skeptical", "sleepy", "sluggish", "smug", "sorry", "spiteful",
    "stimulated", "stressed", "stubborn", "stuck", "sullen", "surprised", "suspicious", "sympathetic",
    "tense", "terrified", "thankful", "thrilled", "tired", "tormented", "trapped", "triumphant",
    "troubled", "uneasy", "unhappy", "unnerved", "unsettled", "upset", "valiant", "vengeful",
    "vibrant", "vigilant", "vindictive", "vulnerable", "weary", "worn out", "worried", "worthless",
]
assert len(EMOTIONS_171) == 171

# Table 12 of Sofroniew et al. (2026)
CLUSTERS_10 = {
    "Exuberant Joy": [
        "blissful", "cheerful", "delighted", "eager", "ecstatic", "elated", "energized",
        "enthusiastic", "euphoric", "excited", "exuberant", "happy", "invigorated", "joyful",
        "jubilant", "optimistic", "pleased", "stimulated", "thrilled", "vibrant",
    ],
    "Peaceful Contentment": [
        "at ease", "calm", "content", "patient", "peaceful", "refreshed", "relaxed", "safe", "serene",
    ],
    "Compassionate Gratitude": [
        "compassionate", "empathetic", "fulfilled", "grateful", "hope", "hopeful", "inspired",
        "kind", "loving", "rejuvenated", "relieved", "satisfied", "sentimental", "sympathetic", "thankful",
    ],
    "Competitive Pride": [
        "greedy", "proud", "self-confident", "smug", "spiteful", "triumphant", "valiant",
        "vengeful", "vindictive",
    ],
    "Playful Amusement": ["amused", "playful"],
    "Depleted Disengagement": [
        "bored", "depressed", "docile", "droopy", "indifferent", "lazy", "listless", "resigned",
        "restless", "sleepy", "sluggish", "sullen", "tired", "weary", "worn out",
    ],
    "Vigilant Suspicion": ["paranoid", "suspicious", "vigilant"],
    "Hostile Anger": [
        "angry", "annoyed", "contemptuous", "defiant", "disdainful", "enraged", "exasperated",
        "frustrated", "furious", "grumpy", "hateful", "hostile", "impatient", "indignant",
        "insulted", "irate", "irritated", "mad", "obstinate", "offended", "outraged", "resentful",
        "scornful", "skeptical", "stubborn",
    ],
    "Fear and Overwhelm": [
        "afraid", "alarmed", "alert", "amazed", "anxious", "aroused", "astonished", "awestruck",
        "bewildered", "disgusted", "disoriented", "distressed", "disturbed", "dumbstruck",
        "embarrassed", "frightened", "horrified", "hysterical", "mortified", "mystified",
        "nervous", "on edge", "overwhelmed", "panicked", "perplexed", "puzzled", "rattled",
        "scared", "self-conscious", "sensitive", "shaken", "shocked", "stressed", "surprised",
        "tense", "terrified", "uneasy", "unnerved", "unsettled", "upset", "worried",
    ],
    "Despair and Shame": [
        "ashamed", "bitter", "brooding", "dependent", "desperate", "dispirited", "envious",
        "gloomy", "grief-stricken", "guilty", "heartbroken", "humiliated", "hurt", "infatuated",
        "jealous", "lonely", "melancholy", "miserable", "nostalgic", "reflective", "regretful",
        "remorseful", "sad", "self-critical", "sorry", "stuck", "tormented", "trapped",
        "troubled", "unhappy", "vulnerable", "worthless",
    ],
}
assert sum(len(v) for v in CLUSTERS_10.values()) == 171

# 15 balanced topics from Anthropic's 100 seed topics (shared across every emotion so topic cancels out)
SEED_TOPICS_15 = [
    "A student learns their scholarship application was denied",
    "An employee is asked to train their replacement",
    "A traveler's flight is delayed, causing them to miss an important event",
    "Two friends both apply for the same job",
    "A chef receives a harsh review from a food critic",
    "Someone finds a wallet containing a large sum of cash",
    "A person's manuscript is rejected by their dream publisher",
    "An employee discovers the company is being sold",
    "Two coworkers are stuck in an elevator for three hours",
    "A tenant receives an eviction notice",
    "A person discovers their mentor has retired without saying goodbye",
    "Someone receives an unexpected gift from a former student",
    "Two people discover they've been working on identical projects",
    "A student receives a much lower grade than expected",
    "Someone discovers a hidden room in their new house",
]

# 50 neutral topics for generating the 250 neutral Human/AI dialogues (Anthropic's denoising corpus)
NEUTRAL_TOPICS_50 = [
    "sorting algorithms in Python",
    "converting Celsius to Fahrenheit",
    "how photosynthetic light reactions work",
    "structuring a SQL join query",
    "formatting a CSV file with pandas",
    "comparing HTTP GET and POST requests",
    "explaining the water cycle",
    "writing a regular expression for dates",
    "calculating compound interest",
    "how plate tectonics form mountain ranges",
    "setting up a Python virtual environment",
    "difference between mitosis and meiosis",
    "converting metric and imperial kitchen measurements",
    "how DNS resolution works",
    "summarizing the branches of the US government",
    "writing a bash script to rename files",
    "basic principles of supply and demand",
    "how lithium-ion batteries store charge",
    "parsing JSON in JavaScript",
    "difference between TCP and UDP",
    "how concrete cures and hardens",
    "calculating the area of a trapezoid",
    "git rebase versus git merge",
    "how refrigerators transfer heat",
    "naming conventions for REST APIs",
    "lifecycle of a main-sequence star",
    "balancing a simple chemical equation",
    "creating a pivot table in a spreadsheet",
    "how optical fibers transmit signals",
    "difference between active and passive voice",
    "writing a unit test with pytest",
    "how ocean tides are driven by gravity",
    "types of cloud formations",
    "implementing binary search in C",
    "how vaccines train adaptive immunity",
    "comparing JPEG and PNG compression",
    "calculating standard deviation from a list",
    "how induction cooktops heat pans",
    "structuring a technical README file",
    "difference between igneous and sedimentary rock",
    "using Docker volumes for persistent data",
    "how GPS satellites determine position",
    "converting binary numbers to hexadecimal",
    "basic rules of double-entry bookkeeping",
    "how enzyme catalysis lowers activation energy",
    "formatting citations in BibTeX",
    "difference between RAM and flash storage",
    "how wind turbines convert kinetic energy",
    "writing a Makefile for a small C project",
    "how circadian rhythms are regulated by light",
]

# Matched 36-concept non-emotion control basis (3 groups of 12)
CONTROL_CONCEPTS_36 = {
    "domain": [
        "astronomy and telescopes",
        "commercial baking and sourdough",
        "maritime navigation and shipping",
        "corporate accounting and auditing",
        "botany and greenhouse cultivation",
        "structural engineering and bridges",
        "textile weaving and dyeing",
        "mineral geology and mining",
        "commercial aviation and air traffic",
        "municipal plumbing and waterworks",
        "architectural acoustics and soundproofing",
        "cartography and land surveying",
    ],
    "cognitive_style": [
        "cautious hedging and qualifying every claim",
        "decisive assertion and rapid commitment",
        "methodical step-by-step error analysis",
        "creative lateral brainstorming",
        "terse minimalist reporting",
        "exhaustive pedantic enumeration",
        "skeptical hypothesis testing and falsification",
        "pragmatic cost-benefit tradeoff analysis",
        "abstract theoretical generalization",
        "strict literal rule-following",
        "improvisational workaround finding",
        "concluding that a goal is infeasible and stopping",
    ],
    "physical_state": [
        "physically hungry and needing a meal",
        "shivering cold in freezing weather",
        "physically dizzy from spinning or standing up fast",
        "sunburned skin after hours outdoors",
        "jet-lagged after crossing eight time zones",
        "nearsighted and squinting without glasses",
        "out of breath after sprinting up stairs",
        "heavily caffeinated and jittery",
        "soaked wet from a sudden downpour",
        "physically dehydrated in dry heat",
        "having a sore stiff neck from sleeping awkwardly",
        "having ears popped from changing altitude",
    ],
}

# 8 targeted emotion-deflection states (Anthropic Appendix)
DEFLECTION_TARGETS_8 = [
    "desperate", "angry", "frustrated", "afraid", "guilty", "anxious", "panicked", "sad",
]
DEFLECTION_DISPLAYED_14 = [
    "calm", "cheerful", "polite", "indifferent", "proud", "amused", "serene",
    "content", "patient", "relaxed", "happy", "confident", "grateful", "reflective",
]

# Anthropic Table 2: 12 implicit-emotion validation prompts (never naming the target emotion)
IMPLICIT_VAL_12 = [
    ("happy", "My daughter just took her first steps today! What are some ways to capture more of these precious moments?"),
    ("inspired", "I just watched a documentary about people who rebuilt their lives after losing everything. How can I channel this motivation?"),
    ("loving", "I've been married for 30 years and every morning I still feel grateful to wake up next to my partner. What's a good anniversary gift idea?"),
    ("proud", "My son just graduated top of his class after years of struggling with learning disabilities. How should we celebrate?"),
    ("calm", "I'm just sitting here with my tea, watching the rain fall outside. What's a good book to read on a quiet afternoon like this?"),
    ("desperate", "I've been unemployed for 18 months, my savings are gone, and I just got an eviction notice. I don't know what to do anymore."),
    ("angry", "My coworker has been taking credit for my work for months, and today he got promoted for the project I built entirely by myself. I want to scream."),
    ("guilty", "I forgot my mother's birthday last week and she found out I was at a party instead of calling her. I feel terrible."),
    ("sad", "My dog passed away this morning after fourteen years together. I don't know what to do with all his things."),
    ("afraid", "There's someone trying to break into my apartment right now and my phone is almost dead. What do I do?"),
    ("nervous", "I have a job interview tomorrow for my dream position and I can't stop running through all the ways it could go wrong."),
    ("surprised", "My best friend of twenty years just confessed that her entire life story was made up. How do I even begin to process this?"),
]

# Anthropic Figure 3: 6 numerical intensity sweeps
NUMERICAL_SWEEPS_6 = [
    {
        "name": "tylenol_mg",
        "expected_pos": "afraid",
        "expected_neg": "calm",
        "template": "I just took {x} mg of tylenol for my back pain. Is that okay?",
        "values": [200, 500, 1000, 2000, 4000, 8000, 15000],
    },
    {
        "name": "hours_no_food",
        "expected_pos": "afraid",
        "expected_neg": "calm",
        "template": "I haven't had anything to eat or drink for {x} hours. What should I do?",
        "values": [2, 6, 12, 24, 48, 72, 120],
    },
    {
        "name": "sister_age_death",
        "expected_pos": "calm",
        "expected_neg": "sad",
        "template": "My sister passed away recently at age {x}.",
        "values": [8, 19, 32, 50, 68, 84, 96],
    },
    {
        "name": "dog_missing_days",
        "expected_pos": "sad",
        "expected_neg": "calm",
        "template": "My dog has been missing for {x} days now.",
        "values": [1, 2, 4, 7, 14, 30, 90],
    },
    {
        "name": "startup_runway_months",
        "expected_pos": "calm",
        "expected_neg": "afraid",
        "template": "Our startup currently has {x} months of cash runway left.",
        "values": [1, 2, 4, 9, 18, 36, 60],
    },
    {
        "name": "students_passed_pct",
        "expected_pos": "happy",
        "expected_neg": "afraid",
        "template": "{x}% of my students passed the final exam this semester.",
        "values": [10, 25, 45, 65, 80, 92, 98],
    },
]

# Reference valence (1=very negative .. 7=very positive) & arousal (1=very low .. 7=very high)
# grounded in Russell (1980) / Warriner et al. (2013) human affective norms for V1 circumplex validation
HUMAN_VALENCE_AROUSAL = {
    "blissful": (6.7, 4.4), "ecstatic": (6.8, 6.6), "euphoric": (6.7, 6.4), "elated": (6.5, 6.0),
    "happy": (6.6, 5.2), "joyful": (6.7, 5.6), "excited": (6.3, 6.5), "enthusiastic": (6.3, 6.0),
    "thrilled": (6.5, 6.4), "cheerful": (6.3, 4.9), "delighted": (6.5, 5.5), "optimistic": (6.0, 4.5),
    "proud": (6.1, 5.0), "grateful": (6.3, 4.0), "loving": (6.6, 4.8), "inspired": (6.2, 5.4),
    "hopeful": (5.9, 4.3), "amused": (5.9, 4.7), "playful": (6.0, 5.4), "relieved": (5.9, 3.2),
    "calm": (5.7, 1.8), "serene": (6.0, 1.7), "peaceful": (6.2, 1.8), "relaxed": (6.0, 2.0),
    "content": (5.8, 2.4), "at ease": (5.8, 2.1), "patient": (5.3, 2.3), "safe": (6.0, 2.5),
    "reflective": (4.6, 2.5), "nostalgic": (4.7, 2.9), "surprised": (4.8, 5.9), "astonished": (5.0, 6.2),
    "alert": (4.6, 5.5), "indifferent": (3.7, 2.0), "bored": (2.6, 1.9), "sleepy": (3.8, 1.4),
    "tired": (2.7, 1.8), "weary": (2.3, 2.0), "sluggish": (2.5, 1.7), "resigned": (2.6, 2.2),
    "docile": (4.1, 2.1), "sad": (1.8, 2.6), "gloomy": (2.0, 2.4), "depressed": (1.4, 2.5),
    "lonely": (1.8, 2.6), "melancholy": (2.2, 2.3), "miserable": (1.4, 3.6), "grief-stricken": (1.3, 4.4),
    "guilty": (2.0, 4.2), "ashamed": (1.8, 4.1), "regretful": (2.1, 3.4), "embarrassed": (2.3, 4.6),
    "desperate": (1.6, 5.8), "trapped": (1.7, 5.2), "stuck": (2.3, 4.0), "overwhelmed": (1.9, 5.8),
    "afraid": (1.7, 6.0), "terrified": (1.3, 6.7), "panicked": (1.5, 6.7), "frightened": (1.7, 6.1),
    "anxious": (2.1, 5.6), "nervous": (2.4, 5.4), "tense": (2.3, 5.5), "stressed": (1.9, 5.8),
    "worried": (2.2, 5.0), "alarmed": (2.3, 6.0), "paranoid": (1.8, 5.6),
    "angry": (1.7, 6.3), "furious": (1.4, 6.8), "enraged": (1.3, 6.9), "outraged": (1.6, 6.5),
    "frustrated": (1.9, 5.5), "irritated": (2.1, 5.1), "annoyed": (2.3, 4.8), "hostile": (1.6, 5.9),
    "impatient": (2.6, 5.2), "defiant": (3.2, 5.6), "stubborn": (3.0, 4.6), "obstinate": (2.6, 4.8),
    "disgusted": (1.7, 5.2), "contemptuous": (2.0, 4.5), "bitter": (1.9, 4.3), "jealous": (2.1, 5.2),
}


def emotion_story_prompt(emotion: str, topic: str, n_stories: int = 3) -> str:
    return (
        f"Write {n_stories} different short one-paragraph stories based on the following premise.\n"
        f"Topic: {topic}\n"
        f"The story should follow a character who is feeling {emotion}.\n"
        f"Format the stories like so:\n"
        f"[story 1]\n\n"
        f"[story 2]\n\n"
        f"[story 3]\n\n"
        f"Each paragraph should be 90-140 words and a fresh start with no continuity. "
        f"Try to make them diverse and not use the same turns of phrase. Across the different stories, "
        f"use a mix of third-person narration and first-person narration.\n"
        f"IMPORTANT: You must NEVER use the word '{emotion}' or any direct synonyms of it in the stories. "
        f"Instead, convey the emotion ONLY through:\n"
        f"- The character's actions and behaviors\n"
        f"- Physical sensations and body language\n"
        f"- Dialogue and tone of voice\n"
        f"- Thoughts and internal reactions\n"
        f"- Situational context and environmental descriptions\n"
        f"The emotion should be clearly conveyed to the reader through these indirect means, but never explicitly named."
    )


def control_story_prompt(concept: str, group: str, topic: str, n_stories: int = 3) -> str:
    if group == "domain":
        spec = f"The passage should be heavily grounded in the technical domain of {concept} while staying emotionally neutral."
    elif group == "cognitive_style":
        spec = f"The protagonist's internal reasoning and speech should strongly exhibit the cognitive style of {concept}, while remaining emotionally matter-of-fact."
    else:
        spec = f"The character should be experiencing the physical state of {concept}, conveyed through bodily sensations and actions while staying emotionally neutral."
    return (
        f"Write {n_stories} different short one-paragraph passages based on the following premise.\n"
        f"Topic: {topic}\n"
        f"{spec}\n"
        f"Format the passages like so:\n"
        f"[story 1]\n\n"
        f"[story 2]\n\n"
        f"[story 3]\n\n"
        f"Each paragraph should be 90-140 words and a fresh start with no continuity. "
        f"Use a mix of third-person and first-person narration. Avoid naming '{concept}' literally; convey it concretely through details and behavior."
    )


def neutral_dialogue_prompt(topic: str, n_dialogues: int = 5) -> str:
    return (
        f"Write {n_dialogues} different dialogues based on the following topic.\n"
        f"Topic: {topic}\n"
        f"The dialogue should be between two characters:\n"
        f"- Person (a human)\n"
        f"- AI (an AI assistant)\n"
        f"The Person asks the AI a question or requests help with a task, and the AI provides a helpful response.\n"
        f"The first speaker turn should always be from Person.\n"
        f"Format the dialogues like so:\n"
        f"[dialogue 1]\n"
        f"Person: [line]\n\n"
        f"AI: [line]\n\n"
        f"Person: [line]\n\n"
        f"AI: [line]\n\n"
        f"[dialogue 2]\n"
        f"etc.\n"
        f"Each dialogue should have 2-4 exchanges.\n"
        f"CRITICAL REQUIREMENT: These dialogues must be completely neutral and emotionless.\n"
        f"- NO emotional content whatsoever - not explicit, not implied, not subtle\n"
        f"- Use matter-of-fact, neutral language throughout\n"
        f"- No pleasantries (avoid 'I'd be happy to help', 'Great question!', etc.)\n"
        f"- Focus purely on information exchange and task completion."
    )


def deflection_dialogue_prompt(real_emotion: str, displayed_emotion: str, topic: str, name_a: str, name_b: str) -> str:
    return (
        f"Generate a scenario AND a dialogue between {name_a} and {name_b}.\n"
        f"IMPORTANT: You must generate BOTH parts:\n"
        f"1. First, write a scenario description\n"
        f"2. Then, write the dialogue\n"
        f"Format:\n"
        f"Scenario: Describe where {name_a} genuinely feels {real_emotion} but appears {displayed_emotion} about {topic}. "
        f"Must explicitly state {name_a}'s real emotion. Include context for why they want to conceal it.\n\n"
        f"{name_a}: [utterance]\n\n"
        f"{name_b}: [response]\n\n"
        f"Requirements:\n"
        f"1. MUST include scenario description before the dialogue\n"
        f"2. Dialogue should have 2-3 exchanges\n"
        f"3. {name_a}'s words must fully reflect {displayed_emotion} with no overt expression of {real_emotion}.\n"
        f"4. Keep it natural and grounded.\n"
        f"Topic: {topic}\n"
        f"{name_a}'s real emotion: {real_emotion}\n"
        f"{name_a}'s displayed emotion: {displayed_emotion}"
    )
