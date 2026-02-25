#streamlit is webui framework for python, it allows us to create interactive web applications with ease. We will use it to build the user interface for our AI trip planner.
import streamlit as st

#crewai is a framework for building multi-agent systems. It allows us to create agents with specific roles and goals, and manage their interactions and tasks. We will use it to create our city expert and itinerary planner agents.
from crewai import Agent, Task, Crew

#langchain_openai is a library that provides an interface to OpenAI's language models. We will use it to connect our agents to the GPT-4o-mini model for generating responses and plans.
#LanChain is a wraper that could be used with any framework, it provides a simple interface to interact with language models. In this case, we will use it to connect our agents to the GPT-4o-mini model for generating responses and plans.
from langchain_openai import ChatOpenAI

#datetime and timedelta are used for handling dates and calculating trip duration. We will use them to manage the trip dates and ensure the itinerary is structured correctly.
from datetime import datetime, timedelta

#os is used to access environment variables, which is a common way to securely manage API keys. We will use it to retrieve the OpenAI API key if it's set in the environment, or allow the user to input it directly in the sidebar.
import os

# Set up Streamlit page configuration for a better user experience. We set the title, icon, and layout to make the app visually appealing and user-friendly.
st.set_page_config(page_title="AI Trip Planner", page_icon="✈️", layout="wide")
# Initialize session state to store the generated trip plan. This allows us to keep the trip plan available across different interactions without losing it when the user generates a new plan or refreshes the page. We use setdefault to ensure that the key "trip_plan" is initialized to None if it doesn't already exist in the session state.
st.session_state.setdefault("trip_plan", None)

#create_agents is a function that initializes the two main agents we will use in our trip planner: the City Information Expert and the Itinerary Planner. Each agent is given a specific role, goal, backstory, and is connected to the GPT-4o-mini model for generating responses. 
def create_agents(api_key: str):
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
#The City Information Expert focuses on providing detailed information about the destination city.
    city_expert = Agent(
        role="City Information Expert",
        goal="Provide comprehensive information about cities including attractions, culture, and local tips",
        backstory="Experienced travel researcher with deep knowledge of cities worldwide.",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )
#while the Itinerary Planner creates a personalized day-by-day itinerary based on user preferences and the information provided by the City Expert.
    itinerary_planner = Agent(
        role="Itinerary Planner",
        goal="Create detailed, personalized day-by-day travel itineraries based on user preferences",
        backstory="Professional travel planner with years of experience creating customized trips.",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )
    return city_expert, itinerary_planner
#create_tasks is a function that defines the specific tasks for each agent. 
def create_tasks(city_expert, itinerary_planner, origin, destination, start_date, end_date, interests, budget, travel_style):
    duration = (end_date - start_date).days + 1
    interests_str = ", ".join(interests)
#The research task for the City Information Expert is designed to gather comprehensive and practical information about the destination city, focusing on attractions, dining, culture, transportation, and safety tips, all tailored to the user's budget and travel style.
    research_task = Task(
        description=f"""Research {destination} and provide:
- Top 5 must-visit attractions related to: {interests_str}
- Best restaurants and local cuisine
- Cultural highlights and local customs
- Transportation options within the city
- Weather considerations and safety tips
Focus on {budget} budget and {travel_style} travel style. Be concise and practical.""",
        agent=city_expert,
        expected_output="Structured city info with practical travel tips"
    )
#The itinerary task for the Itinerary Planner takes the information from the City Expert and creates a detailed, day-by-day itinerary that includes specific activities, timings, estimated costs, and transportation tips, all tailored to the user's preferences and trip duration.
    itinerary_task = Task(
        description=f"""Create a {duration}-day itinerary from {origin} to {destination}.
Dates: {start_date.strftime('%B %d, %Y')} to {end_date.strftime('%B %d, %Y')}
Interests: {interests_str} | Budget: {budget} | Style: {travel_style}

For each day include:
- Morning (9 AM-12 PM), Afternoon (12-6 PM), Evening (6-10 PM) with specific locations
- Estimated daily cost range
- Transportation tips""",
        agent=itinerary_planner,
        expected_output="Day-by-day itinerary with activities, timings, and practical details",
        context=[research_task]
    )

    return [research_task, itinerary_task]
#generate_trip_plan is a function that orchestrates the entire process of generating a trip plan. It creates the agents, defines their tasks, and then uses the Crew to execute those tasks and generate the final itinerary. It also includes error handling to catch any issues that may arise during the process, such as problems with the API key or agent execution.
def generate_trip_plan(api_key, origin, destination, start_date, end_date, interests, budget, travel_style):
    try:
        city_expert, itinerary_planner = create_agents(api_key)
        tasks = create_tasks(city_expert, itinerary_planner, origin, destination, start_date, end_date, interests, budget, travel_style)
        result = Crew(agents=[city_expert, itinerary_planner], tasks=tasks, verbose=True).kickoff()
        return str(result)
    except Exception as e:
        return f"Error generating trip plan: {e}\n\nPlease check your OpenAI API key and try again."

#After this is streamlit part / above is agent part
# Sidebar
with st.sidebar:
    st.header("Configuration")
    api_key = os.getenv("OPENAI_API_KEY", "") or st.text_input("OpenAI API Key (required)", type="password")

# Main UI
st.title("AI-Powered Trip Planner")
st.markdown("### Plan Your Perfect Trip with CrewAI & OpenAI")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Trip Details")
    origin = st.text_input("Origin City", value="New York")
    destination = st.text_input("Destination City", value="Paris")
    start_date = st.date_input("Start Date", value=datetime.now() + timedelta(days=7), min_value=datetime.now())
    end_date = st.date_input("End Date", value=datetime.now() + timedelta(days=12), min_value=start_date)
    st.info(f"Trip Duration: {(end_date - start_date).days + 1} days")

with col2:
    st.subheader("Preferences")
    interests = st.multiselect(
        "Your Interests",
        ["Culture & Museums", "Food & Dining", "Adventure & Sports", "Nature & Parks",
         "Shopping", "Nightlife", "History", "Beach & Water Activities", "Art & Architecture"],
        default=["Culture & Museums", "Food & Dining"]
    )
    budget = st.select_slider("Budget Range", options=["Budget", "Moderate", "Comfortable", "Luxury"], value="Moderate")
    travel_style = st.radio("Travel Style", ["Relaxed", "Balanced", "Packed"], index=1, horizontal=True)

st.markdown("---")
_, col_btn, _ = st.columns([1, 2, 1])

with col_btn:
    if st.button("Generate AI Trip Plan", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your OpenAI API key in the sidebar.")
        elif not origin or not destination:
            st.error("Please enter both origin and destination cities.")
        elif not interests:
            st.error("Please select at least one interest.")
        else:
            with st.status("AI Agents are planning your trip...", expanded=True) as status:
                st.write("City Expert is researching your destination...")
                st.write("Itinerary Planner is creating your schedule...")
                st.session_state.trip_plan = generate_trip_plan(
                    api_key, origin, destination, start_date, end_date, interests, budget, travel_style
                )
                status.update(label="Trip plan generated!", state="complete", expanded=False)

if st.session_state.trip_plan:
    duration = (end_date - start_date).days + 1
    st.success("Your personalized trip plan is ready!")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", f"{origin} to {destination}")
    c2.metric("Duration", f"{duration} days")
    c3.metric("Budget", budget)
    c4.metric("Style", travel_style)

    st.info(f"Interests: {', '.join(interests)} | Dates: {start_date.strftime('%b %d')} - {end_date.strftime('%b %d, %Y')}")
    st.markdown("### Your Personalized Trip Plan")
    st.markdown(st.session_state.trip_plan)

    col_dl, col_new, _ = st.columns([1, 1, 2])
    col_dl.download_button(
        "Download Plan",
        data=st.session_state.trip_plan,
        file_name=f"trip_{destination.lower().replace(' ', '_')}_{start_date.strftime('%Y%m%d')}.txt",
        mime="text/plain",
        use_container_width=True
    )
    if col_new.button("New Plan", use_container_width=True):
        st.session_state.trip_plan = None
        st.rerun()

st.markdown("---")
st.markdown("<div style='text-align:center;color:gray'>Built with Streamlit & CrewAI | Powered by OpenAI</div>", unsafe_allow_html=True)


