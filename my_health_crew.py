import os
import pandas as pd
import json
from datetime import datetime
from crewai import Agent, Task, Crew, LLM
from crewai import Process # <--- Requirement 1
from crewai.tools import BaseTool
from langchain_community.tools import DuckDuckGoSearchRun
from dotenv import load_dotenv

# 1. ENVIRONMENT SETUP
load_dotenv()
smart_llm = LLM(model="gpt-4o", api_key=os.getenv("OPENAI_API_KEY"))
cheap_llm = LLM(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

# NEW: Explicitly define the Manager's brain
manager_llm = smart_llm

# --- TOOL 1: PERSISTENT MEMORY ---
class MemoryTool(BaseTool):
    name: str = "Memory Tool"
    description: str = "Read from or write to the long-term memory log to ensure variety and learn from past runs."

    def _run(self, command: str, entry: str = "") -> str:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        memory_file = os.path.join(script_dir, 'crew_memory.json')
        
        if not os.path.exists(memory_file):
            with open(memory_file, 'w') as f:
                json.dump({"past_meals": [], "user_feedback": []}, f)

        try:
            with open(memory_file, 'r') as f:
                memory_data = json.load(f)

            if command == "recall":
                return f"Past Experience: {json.dumps(memory_data)}"
            
            elif command == "save_meal":
                memory_data["past_meals"].append({
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "meal": entry
                })
                memory_data["past_meals"] = memory_data["past_meals"][-10:] 
                with open(memory_file, 'w') as f:
                    json.dump(memory_data, f, indent=4)
                return "SUCCESS: Memory updated."

        except Exception as e:
            # THIS MUST BE ALIGNED WITH 'try' ABOVE
            return f"Memory Error: {str(e)}"



# --- TOOL 2: LOCAL HEALTH DATA ---
class LocalHealthTool(BaseTool):
    name: str = "Local Health Metrics Tool"
    description: str = "Read current body weight and lift progress from the local health_metrics.csv file."

    def _run(self, query: str = "") -> str:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(script_dir, 'health_metrics.csv')
            df = pd.read_csv(file_path)
            latest = df.iloc[-1]
            return f"Latest Metrics: Weight: {latest['Body_Weight']}lbs, Squat: {latest['Squat_Max']}lbs, Deadlift: {latest['Deadlift_Max']}lbs."
        except Exception as e:
            return f"Error reading file: {str(e)}"

# --- TOOL 3: SEARCH ---
search_engine = DuckDuckGoSearchRun()
class MySearchTool(BaseTool):
    name: str = "Search Tool"
    description: str = "Useful for finding high-protein vegetarian recipes. Minimum 40g protein per serving."

    def _run(self, query: str) -> str:
        try:
            refined_query = f"{query} vegetarian recipes minimum 40g protein per serving"
            return search_engine.run(refined_query)
        except Exception as e:
            return f"Search error: {str(e)}. Proceeding with internal knowledge."

# --- TOOL 4: FILE SYSTEM ---

# --- TOOL 4: FILE SYSTEM ---
class FileSaveTool(BaseTool):
    name: str = "File Save Tool"
    description: str = "Saves meal plans or updates the master history log."

    def _run(self, mode: str, filename: str = "output.md", content: str = "", protein: str = "0", fiber: str = "0", calories: str = "0") -> str:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if mode == 'save_file':
                timestamp = datetime.now().strftime("%Y-%m-%d")
                base_name = filename.replace(".md", "")
                final_filename = os.path.join(script_dir, f"{base_name}_{timestamp}.md")
                if not content or len(content) < 10:
                    return "Error: Content was too short."
                with open(final_filename, "w", encoding="utf-8") as f:
                    f.write(content)
                return f"SUCCESS: Saved to {final_filename}"
            
            elif mode == 'append_history':
                history_file = os.path.join(script_dir, 'master_health_log.csv')
                today = datetime.now().strftime("%Y-%m-%d")
                
                # New data row
                new_data = pd.DataFrame([[today, protein, fiber, calories]], 
                                       columns=['Date', 'Protein_g', 'Fiber_g', 'Calories'])

                if os.path.exists(history_file):
                    df = pd.read_csv(history_file)
                    df = df[df['Date'] != today]
                    df = pd.concat([df, new_data], ignore_index=True)
                    df.to_csv(history_file, index=False)
                else:
                    new_data.to_csv(history_file, index=False)
                    
                return f"SUCCESS: Master log updated (Deduplicated for {today})."

        except Exception as e:  # <--- THIS WAS MISSING
            return f"FileSaveTool Error: {str(e)}"

            
# INITIALIZE TOOLS
memory_tool = MemoryTool()
local_data_tool = LocalHealthTool()
search_tool = MySearchTool()
file_save_tool = FileSaveTool()

# --- AGENTS ---
macro_guard = Agent(
    role='Macro Guard',
    goal='Audit recipes against 150g protein targets and update the health log.',
    backstory="Precision-focused auditor who uses the File Save Tool for history and the Health Metrics tool for tracking.",
    llm=smart_llm, 
    tools=[local_data_tool, file_save_tool],
    verbose=True,
    allow_delegation=True,
    max_iter=25
)

longevity_coach = Agent(
    role='Longevity Coach',
    goal='Optimize recovery based on compound lift PRs.',
    backstory="50+ Strength Specialist who adjusts fiber and carbs based on squat/deadlift progress.",
    llm=cheap_llm,
    tools=[local_data_tool],
    verbose=True,
    max_iter=15
)

sourcing_specialist = Agent(
    role='Sourcing Specialist',
    goal='Build varied meal plans using Memory to avoid repetition.',
    backstory="Vegetarian logistics expert who recalls past plans to ensure the user never gets bored.",
    llm=smart_llm,
    tools=[search_tool, file_save_tool, memory_tool],
    verbose=True,
    allow_delegation=True,
    max_iter=25
)

# --- TASKS ---
dinner_task = Task(
    description=(
        "1. CALL Memory Tool (command='recall') to check past meals. "
        "2. Research a NEW 3-day high-protein vegetarian dinner plan. "
        "3. Audit with Macro Guard. "
        "4. Once approved, use FileSaveTool (mode='save_file', filename='meal_plan.md') "
        "AND use Memory Tool (command='save_meal') to record the plan summary."
    ),
    expected_output="A confirmation of a saved unique meal plan and updated memory.",
    agent=sourcing_specialist
)

grocery_task = Task(
    description=(
        "1. Read the approved dinner_task plan. "
        "2. Use FileSaveTool (mode='save_file', filename='grocery_list.md') to save all ingredients."
    ),
    expected_output="Confirmation that grocery_list.md was saved.",
    agent=sourcing_specialist,
    context=[dinner_task]
)

summary_task = Task(
    description=(
        "1. Extract the daily protein count from the meal plan. "
        "2. IF THE PROTEIN IS BELOW 150g: Do NOT update the CSV. Instead, send "
        "a 'REJECTION' message to the Sourcing Specialist with the exact protein "
        "count and demand 3 specific high-protein vegetarian additions. "
        "3. IF PROTEIN IS 150g+: Use FileSaveTool (mode='append_history') and "
        "provide a victory summary."
    ),
    expected_output="A successful CSV update ONLY if the 150g protein goal is met.",
    agent=macro_guard,
    context=[dinner_task]
)


# --- CREW ---
health_crew = Crew(
    agents=[macro_guard, sourcing_specialist, longevity_coach],
    tasks=[dinner_task, grocery_task, summary_task],
    process=Process.hierarchical, # The Orchestrator
    manager_llm=manager_llm,      # Points to the 'CEO' brain you just defined
    verbose=True,
    memory=True                   # Adds short-term conversation memory between agents
)

print("### Launching Elite Health Crew with Persistent Memory... ###")
result = health_crew.kickoff()
print("\n" + "="*30 + "\nFINAL OUTPUT\n" + "="*30 + f"\n{result}")