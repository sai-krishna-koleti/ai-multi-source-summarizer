from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain


def get_chain_type(doc_count):

    if doc_count <= 5:
        return "stuff"

    elif doc_count <= 20:
        return "refine"

    else:
        return "map_reduce"


def generate_summary(
    docs,
    llm,
    summary_length
):

    chain_type = get_chain_type(len(docs))
    prompt_template = """
        You are an expert summarization assistant.

        Summarize the following content into bullet points.

        Summary Length: {summary_length}

        Guidelines:

        Short:
        - 5 bullet points

        Medium:
        - 10 bullet points

        Detailed:
        - 15-20 bullet points

        Content:
        {text}

        Summary:
        """

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=[
            "text",
            "summary_length"
        ]
    )

    if chain_type == "stuff":

        chain = load_summarize_chain(
            llm=llm,
            chain_type="stuff",
            prompt=prompt
        )

    elif chain_type == "refine":

        chain = load_summarize_chain(
            llm=llm,
            chain_type="refine",
            prompt=prompt
        )

    else:

        chain = load_summarize_chain(
            llm=llm,
            chain_type="map_reduce",
            prompt=prompt
        )

    summary = chain.invoke(
        {
            "input_documents": docs,
            "summary_length": summary_length
        }
    )

    return summary["output_text"]