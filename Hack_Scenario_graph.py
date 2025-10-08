from langchain_openai import ChatOpenAI
from openai import OpenAI
import httpx
 
# Initialize LLM
def get_eli_chat_model(temperature: float = 0.0, model_name: str = "qwen2.5-7b"):
    # Create an instance of the OpenAI client
    client = OpenAI(
        api_key="xxx",
        base_url="xxx",
        http_client=httpx.Client(verify=False),
    )
    # Create an instance of ChatOpenAI
    llm = ChatOpenAI(
        
        model=model_name,
        temperature=temperature,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key="eli-18edf06d-cab1-414c-b7f0-623c60eb291b",
        base_url="https://gateway.eli.gaia.gic.ericsson.se/api/openai/v1",
    )
    # Now we plug the OpenAI client into our langchain-openai interface
    llm.client = client.chat.completions
    return llm

llm = get_eli_chat_model()
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, StateGraph, START

def create_agent(llm, system_message: str):
    """Create an agent."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                " You are a helpful AI assistant, collaborating with other assistants."
                " If you are unable to fully answer, that's OK, another assistant "
                " will help where you left off. Execute what you can to make progress."
                " Remember to focus on your given task only, do not do another assistant work ."
                " If you or any of the other assistants have the final answer or deliverable,"
                " prefix your response with FINAL ANSWER so the team knows to stop."
                " \n{system_message}",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    prompt = prompt.partial(system_message=system_message)
    return prompt | llm

import operator
from typing import Annotated, Sequence, TypedDict, List
 
 
class AgentState(TypedDict):
    sender: str
    messages: Annotated[Sequence[BaseMessage], operator.add]

import functools
 
def agent_node(state, agent, name):
    result = agent.invoke(state)
    return {
        "messages": [result],
        "sender": name,
    }
 
# Test Scenarios Writer and Reviewer Agents
test_scenario_writer_agent = create_agent(
    llm=llm,
    system_message="""
        You must provide a set of coherent and well defined test scenarios for another agent to write codes,
        or improve existant test scenarions following given instructions.
        You must not provide codes or other functions that are not you primary objective.
    """
)
ts_writer_node = functools.partial(agent_node, agent=test_scenario_writer_agent, name="ScenarioWriter")
 
test_scenario_reviewer_agent = create_agent(
    llm,
    system_message="""
        You must review a set of test scenarios,
        and if the test scenarios needs enhancement you must prefix your response with REWRITE and provide instructions on how to improve.
        You must not provide codes or other functions that are not you primary objective.
    """,
)
ts_reviewer_node = functools.partial(agent_node, agent=test_scenario_reviewer_agent, name="ScenarioReviewer")
 
# Test Code Writer and Reviewer
test_code_writer_agent = create_agent(
    llm=llm,
    system_message=f"You must write python code for test scenarios",
)
tc_writer_node = functools.partial(agent_node, agent=test_code_writer_agent, name="CodeWriter")
 
test_code_reviewer_agent = create_agent(
    llm=llm,
    system_message=f"""
        You must review python code,
        and if the code needs enhancement you must prefix your response with REWRITE and provide instructions on how to improve.
        You must not provide codes or other functions that are not you primary objective.
    """,
)
tc_reviewer_node = functools.partial(agent_node, agent=test_code_reviewer_agent, name="CodeReviewer")
from typing import Literal
 
 
def router(state) -> Literal["__end__", "continue", "rewrite"]:
    # This is the router
    messages = state["messages"]
    last_message = messages[-1]
    if "REWRITE" in last_message.content:
        return "rewrite"
    if "FINAL ANSWER" in last_message.content:
        # Any agent decided the work is done
        return "__end__"
    return "continue"
 
# Create Workflow
workflow = StateGraph(AgentState)
 
workflow.add_node("ScenarioWriter", ts_writer_node)
workflow.add_node("ScenarioReviewer", ts_reviewer_node)
workflow.add_node("CodeWriter", tc_writer_node)
workflow.add_node("CodeReviewer", tc_reviewer_node)
 
workflow.add_conditional_edges(
    "ScenarioWriter",
    router,
    {
        "continue": "ScenarioReviewer",
        "__end__": END
    },
)
 
workflow.add_conditional_edges(
    "ScenarioReviewer",
    router,
    {
        "continue": "CodeWriter",
        "rewrite": "ScenarioWriter",
        "__end__": "CodeWriter"
    },
)
 
workflow.add_conditional_edges(
    "CodeWriter",
    router,
    {
        "continue": "CodeReviewer",
        "__end__": END
    },
)
 
workflow.add_conditional_edges(
    "CodeReviewer",
    router,
    {
        "continue": "ScenarioWriter",
        "rewrite": "CodeWriter",
        "__end__": END
    },
)
 
 
workflow.add_edge(START, "ScenarioWriter")
graph = workflow.compile()

objective = """
    As a user, I want to securely log in to the application using my email and password, so I can access my personalized dashboard and features.
    The system should also support role-based access control to restrict access to specific areas of the application based on user roles (e.g., admin, user, guest)."
"""
 
events = graph.stream(
    {
        "messages": [
            HumanMessage(
                content=f" I would like for you to write 3 test scenarios, for this this objective : {objective}"
                f" for each test scenario I would like a python code script."
                " Once you code it up, finish."
            )
        ],
    },
    # Maximum number of steps to take in the graph
    {"recursion_limit": 150},
)

for s in events:
    print("#"*50)
    for k,v  in s.items():
        print(f"{k} : \n", s[k]['messages'][-1].content)
    print()