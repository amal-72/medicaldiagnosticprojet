import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from app.state import MedicalState

load_dotenv()

llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"))

QUESTIONS = [
    "Quels sont vos symptômes principaux ?",
    "Depuis combien de temps avez-vous ces symptômes ?",
    "Avez-vous de la fièvre ? Si oui, combien de degrés ?",
    "Avez-vous des antécédents médicaux importants ?",
    "Prenez-vous des médicaments actuellement ?",
]


def diagnostic_agent_node(state: MedicalState) -> dict:
    print("[DiagnosticAgent] Démarrage...")

    # Récupère le cas initial du patient
    initial_case = ""
    for msg in state.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            initial_case = msg.get("content", "")
        elif hasattr(msg, "content"):
            initial_case = msg.content

    # Simule les réponses patient (Phase 1)
    # En Phase 2 : ces réponses viendront du vrai patient via le frontend
    patient_responses = [
        initial_case if initial_case else "Fièvre et maux de tête.",
        "Depuis 3 jours.",
        "Oui, 38.5°C.",
        "Aucun antécédent.",
        "Aucun médicament.",
    ]

    # Construit le contexte pour le LLM
    qa_text = "\n".join([
        f"Q: {QUESTIONS[i]}\nR: {patient_responses[i]}"
        for i in range(len(QUESTIONS))
    ])

    # Demande au LLM de produire la synthèse clinique
    messages = [
        SystemMessage(content=(
            "Tu es un assistant médical académique. "
            "Tu produis uniquement des orientations cliniques préliminaires. "
            "Tu ne poses jamais de diagnostic définitif. "
            "Réponds toujours en français."
        )),
        HumanMessage(content=(
            f"Voici les réponses d'un patient à 5 questions :\n\n{qa_text}\n\n"
            "Produis une synthèse clinique préliminaire courte (3-4 phrases maximum)."
        )),
    ]

    print("[DiagnosticAgent] Appel LLM pour la synthèse...")
    response = llm.invoke(messages)
    diagnostic_summary = response.content

    # Recommandation intermédiaire
    messages2 = [
        SystemMessage(content=(
            "Tu es un assistant médical académique. "
            "Tu proposes uniquement des recommandations générales et prudentes. "
            "Jamais de prescription médicamenteuse. Réponds en français."
        )),
        HumanMessage(content=(
            f"Sur la base de cette synthèse :\n{diagnostic_summary}\n\n"
            "Propose une recommandation intermédiaire prudente "
            "(repos, hydratation, surveillance, quand consulter)."
        )),
    ]

    print("[DiagnosticAgent] Appel LLM pour la recommandation intermédiaire...")
    response2 = llm.invoke(messages2)
    interim_care = response2.content

    print("[DiagnosticAgent] Terminé.")

    return {
        "question_count":     len(QUESTIONS),
        "patient_responses":  patient_responses,
        "diagnostic_summary": diagnostic_summary,
        "interim_care":       interim_care,
    }