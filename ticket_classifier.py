
import csv
import os

import mock_llm
from llm_client import call_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def call_classifier(prompt_value):
    """Send LangChain messages to the mock LLM and return its response."""
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_map[msg.type],
            "content": msg.content
        }
        for msg in prompt_value.to_messages()
    ]

    return call_llm(messages)


def build_chain(system_prompt):
    """Build a LangChain ticket-classification chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | call_classifier | StrOutputParser()


def run_classification(chain, tickets):
    """Classify all supplied tickets and return their predictions."""
    predictions = []

    for i, ticket in enumerate(tickets, start=1):
        print(f"Processing ticket {i}/{len(tickets)}...")
        result = chain.invoke({"ticket": ticket["text"]})
        predictions.append(result.strip())

    return predictions


def main():
    """Run weak, zero-shot and few-shot ticket classification."""
    raw_dir = os.path.join("data", "raw")
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(raw_dir, "tickets.csv"),
              newline="", encoding="utf-8") as file:
        tickets = list(csv.DictReader(file))

    # Remove the four unreadable tickets.
    tickets = [t for t in tickets if t["text"].strip() != "..."]

    with open(os.path.join(raw_dir, "few_shot_examples.csv"),
              newline="", encoding="utf-8") as file:
        examples = list(csv.DictReader(file))

    weak_prompt = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    strong_prompt = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.
Classify the customer's ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.

Respond with only the label.
Do not create new labels.
"""

    few_shot_prompt = strong_prompt + "\nExamples:\n"

    for example in examples:
        few_shot_prompt += (
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}\n"
        )

    # Run weak prompt.
    mock_llm.reset()
    weak_chain = build_chain(weak_prompt)
    weak_predictions = run_classification(weak_chain, tickets)

    # Run strong zero-shot prompt.
    mock_llm.reset()
    zero_chain = build_chain(strong_prompt)
    zero_predictions = run_classification(zero_chain, tickets)
    zero_calls = mock_llm._state["calls"]
    zero_retries = zero_calls - len(tickets)

    # Run few-shot prompt.
    mock_llm.reset()
    few_chain = build_chain(few_shot_prompt)
    few_predictions = run_classification(few_chain, tickets)
    few_calls = mock_llm._state["calls"]
    few_retries = few_calls - len(tickets)

    # Save classification results.
    output_path = os.path.join(
        output_dir, "ticket_classification.csv"
    )

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "ticket_id", "true_category", "zero_shot", "few_shot"
        ])

        for ticket, zero, few in zip(
            tickets, zero_predictions, few_predictions
        ):
            writer.writerow([
                ticket["ticket_id"],
                ticket["true_category"],
                zero,
                few
            ])

    # Calculate results.
    print("\nTICKET CLASSIFICATION RESULTS")
    print("-----------------------------")

    print(
        "Weak valid labels:",
        sum(p in VALID_LABELS for p in weak_predictions),
        "of", len(tickets)
    )

    for name, predictions, retries in [
        ("Zero-shot", zero_predictions, zero_retries),
        ("Few-shot", few_predictions, few_retries)
    ]:
        valid = sum(p in VALID_LABELS for p in predictions)
        correct = sum(
            p == t["true_category"]
            for p, t in zip(predictions, tickets)
        )

        accuracy = correct / len(tickets) * 100

        print(f"\n{name}:")
        print("Valid labels:", valid, "of", len(tickets))
        print("Correct predictions:", correct)
        print(f"Accuracy: {accuracy:.2f}%")
        print("Recovered rate limits:", retries)

    print("\nFEW-SHOT INCORRECT TICKETS")
    for ticket, prediction in zip(tickets, few_predictions):
        if prediction != ticket["true_category"]:
            print(
                ticket["ticket_id"],
                "| Actual:", ticket["true_category"],
                "| Predicted:", prediction,
                "| Text:", ticket["text"]
            )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
