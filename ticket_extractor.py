
import csv
import json
import os
from typing import Literal

import mock_llm
from llm_client import call_llm
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException


class TicketRecord(BaseModel):
    """Validate the information extracted from a support ticket."""

    subscriber_id: str | None = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def call_classifier(prompt_value):
    """Send LangChain messages to the mock LLM."""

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


def show_validation_examples():
    """Demonstrate Pydantic validation with three examples."""

    print("\nPYDANTIC VALIDATION EXAMPLES")

    example = TicketRecord(
        category="billing",
        urgency="3",
        wants_refund=True
    )
    print("String urgency converted:", example.urgency)

    for data in [
        {
            "category": "billing",
            "urgency": 9,
            "wants_refund": True
        },
        {
            "category": "refund",
            "urgency": 3,
            "wants_refund": True
        }
    ]:
        try:
            TicketRecord(**data)
        except ValidationError as error:
            for item in error.errors():
                print("Field:", item["loc"][0],
                      "| Error:", item["type"])


def main():
    """Extract, validate and save all 150 support tickets."""

    show_validation_examples()

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the ticket information and return valid JSON.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | call_classifier | parser

    input_path = os.path.join("data", "raw", "tickets.csv")
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, newline="", encoding="utf-8") as file:
        tickets = list(csv.DictReader(file))

    mock_llm.reset()

    output_path = os.path.join(
        output_dir, "ticket_extractions.jsonl"
    )

    first_attempt_failures = {
        "invalid_json": 0,
        "schema_validation": 0
    }

    outcomes = {
        "first_attempt": 0,
        "after_retry": 0,
        "manual_review": 0
    }

    valid_records = []

    with open(output_path, "w", encoding="utf-8") as file:

        for i, ticket in enumerate(tickets, start=1):

            print(f"Processing ticket {i}/{len(tickets)}...")

            prompt_value = prompt.invoke({
                "ticket": ticket["text"]
            })

            messages = [
                {
                    "role": {
                        "system": "system",
                        "human": "user",
                        "ai": "assistant"
                    }[msg.type],
                    "content": msg.content
                }
                for msg in prompt_value.to_messages()
            ]

            record = None
            status = "manual_review"
            attempts = 0

            for attempt in range(3):
                attempts += 1

                try:
                    if attempt == 0:
                        record = chain.invoke({
                            "ticket": ticket["text"]
                        })
                    else:
                        raw = call_llm(messages)
                        record = parser.parse(raw)

                    status = (
                        "valid_first_attempt"
                        if attempt == 0
                        else "valid_after_retry"
                    )
                    break

                except OutputParserException as error:

                    if attempt == 0:
                        error_text = str(error).lower()

                        if "json" in error_text:
                            first_attempt_failures[
                                "invalid_json"
                            ] += 1
                        else:
                            first_attempt_failures[
                                "schema_validation"
                            ] += 1

                    bad_reply = getattr(
                        error, "llm_output", None
                    )

                    if bad_reply is None:
                        bad_reply = ""

                    messages.append({
                        "role": "assistant",
                        "content": bad_reply
                    })

                    messages.append({
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: " + str(error)
                        )
                    })

                if attempt == 2:
                    status = "manual_review"

            outcomes[
                "first_attempt"
                if status == "valid_first_attempt"
                else "after_retry"
                if status == "valid_after_retry"
                else "manual_review"
            ] += 1

            if record is not None:
                valid_records.append(record)

            result = {
                "ticket_id": ticket["ticket_id"],
                "status": status,
                "attempts": attempts,
                "record": (
                    record.model_dump()
                    if record is not None
                    else None
                )
            }

            file.write(json.dumps(result) + "\n")

    print("\nSTRUCTURED EXTRACTION RESULTS")
    print("-----------------------------")
    print("Total tickets:", len(tickets))
    print("Valid first attempt:", outcomes["first_attempt"])
    print("Valid after retry:", outcomes["after_retry"])
    print("Manual review:", outcomes["manual_review"])

    print("\nFIRST ATTEMPT FAILURE TYPES")
    print("Invalid JSON:", first_attempt_failures["invalid_json"])
    print(
        "Schema validation:",
        first_attempt_failures["schema_validation"]
    )

    print("\nVALID RECORD DETAILS")
    print(
        "Wants refund:",
        sum(r.wants_refund for r in valid_records)
    )
    print(
        "Null subscriber IDs:",
        sum(r.subscriber_id is None for r in valid_records)
    )

    print("\nTotal LLM calls:", mock_llm._state["calls"])
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
