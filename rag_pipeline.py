import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from dotenv import load_dotenv

# This line loads the secret keys from your .env file
load_dotenv()

# --- Configuration ---
# Get credentials securely from the environment
IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID")

# --- Load Local Assets ---
# Load the recipe 'map' we created in the previous step
print("Loading RAG assets...")
index = faiss.read_index('recipe_index.faiss')
with open('recipe_data.pkl', 'rb') as f:
    recipe_data = pickle.load(f)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Assets loaded.")

# --- IBM Watsonx Model Setup ---
def get_model(model_id, params):
    """Initializes the AI model from IBM Cloud."""
    return Model(
        model_id=model_id,
        params=params,
        credentials={"apikey": IBM_API_KEY, "url": "https://us-south.ml.cloud.ibm.com"},
        project_id=IBM_PROJECT_ID
    )

# --- RAG Core Functions ---
def retrieve_context(query_text, k=3):
    """Finds the top-k most relevant recipes from our local files."""
    query_embedding = embedding_model.encode([query_text])
    distances, indices = index.search(np.array(query_embedding).astype('float32'), k)
    return [recipe_data[i] for i in indices[0]]

def generate_recipe(user_ingredients):
    """The main function that connects to IBM Cloud to generate a recipe."""
    if not IBM_API_KEY or not IBM_PROJECT_ID:
        return "Error: IBM Cloud credentials are not set. Please check your .env file."

    # 1. Retrieve relevant recipes from our local files
    context = "\n---\n".join(retrieve_context(user_ingredients))

    # 2. Augment: Create the detailed prompt for the AI
    prompt_template = f"""You are a helpful chef who creates recipes using only the ingredients provided.

**User's Ingredients:**
{user_ingredients}

**Here are some similar recipes for inspiration:**
{context}

**Your Task:**
1. Create a clear, step-by-step recipe using ONLY the user's ingredients.
2. Give the recipe a creative name.
3. If a basic ingredient like oil, salt, or water is obviously missing, you can assume it's available and mention it.
4. Format the output cleanly using Markdown.
"""

    # 3. Generate: Send the prompt to the IBM Granite model
    gen_params = {
        GenParams.DECODING_METHOD: "greedy",
        GenParams.MIN_NEW_TOKENS: 150,
        GenParams.MAX_NEW_TOKENS: 600,
    }
    
    # This ID specifies which AI model to use from the IBM Cloud catalog
    granite_model = get_model("ibm/granite-13b-instruct-v2", gen_params) 
    
    print("Generating recipe from IBM Cloud...")
    generated_response = granite_model.generate_text(prompt=prompt_template)
    print("Generation complete.")
    
    return generated_response