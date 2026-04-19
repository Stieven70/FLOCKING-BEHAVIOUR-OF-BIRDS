import streamlit as st
import numpy as np
import pandas as pd
import time

# Page configuration
st.set_page_config(page_title="Boids Flocking Simulation", layout="wide")
st.title("🐦 Boids Flocking Simulation")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Simulation Settings")
num_boids = st.sidebar.slider("Number of Boids", 10, 200, 50)
speed_limit = st.sidebar.slider("Max Speed", 0.5, 5.0, 2.0)
vision_radius = st.sidebar.slider("Vision Radius", 5.0, 50.0, 15.0)

st.sidebar.subheader("Rule Weights")
sep_w = st.sidebar.slider("Separation (Avoid)", 0.0, 1.0, 0.5)
ali_w = st.sidebar.slider("Alignment (Match)", 0.0, 1.0, 0.3)
coh_w = st.sidebar.slider("Cohesion (Center)", 0.0, 1.0, 0.2)

if st.sidebar.button("Reset Simulation"):
    st.session_state.clear()

# --- INITIALIZE SIMULATION STATE ---
if 'pos' not in st.session_state or len(st.session_state.pos) != num_boids:
    st.session_state.pos = np.random.uniform(0, 100, (num_boids, 2))
    st.session_state.vel = np.random.uniform(-1, 1, (num_boids, 2))

chart_placeholder = st.empty()

# --- THE PHYSICS ENGINE ---
def apply_boids_rules(pos, vel, vision, s_w, a_w, c_w):
    num = len(pos)
    new_vel = vel.copy()
    
    for i in range(num):
        # 1. Calculate distances to all other boids
        diff = pos - pos[i]
        distances = np.linalg.norm(diff, axis=1)
        
        # 2. Identify neighbors within vision radius (excluding self)
        neighbors = (distances > 0) & (distances < vision)
        
        if np.any(neighbors):
            neighbor_pos = pos[neighbors]
            neighbor_vel = vel[neighbors]
            
            # RULE 1: Separation (Steer to avoid crowding local flockmates)
            # Push away from neighbors based on how close they are
            separation = np.sum(pos[i] - neighbor_pos, axis=0)
            
            # RULE 2: Alignment (Steer towards the average heading of local flockmates)
            alignment = np.mean(neighbor_vel, axis=0) - vel[i]
            
            # RULE 3: Cohesion (Steer to move toward the average position of local flockmates)
            cohesion = np.mean(neighbor_pos, axis=0) - pos[i]
            
            # Apply weighted forces to the velocity
            new_vel[i] += (separation * s_w) + (alignment * a_w) + (cohesion * c_w)

    # Limit speed so they don't accelerate to infinity
    norms = np.linalg.norm(new_vel, axis=1, keepdims=True)
    new_vel = np.where(norms > speed_limit, (new_vel / norms) * speed_limit, new_vel)
    
    return new_vel

# --- ANIMATION LOOP ---
while True:
    # Calculate new velocities based on the 3 rules
    st.session_state.vel = apply_boids_rules(
        st.session_state.pos, 
        st.session_state.vel, 
        vision_radius, sep_w, ali_w, coh_w
    )
    
    # Update positions by adding the velocity
    st.session_state.pos += st.session_state.vel
    
    # Boundary handling: Screen Wrap (Pac-Man style)
    st.session_state.pos %= 100
    
    # Prepare data for rendering
    df = pd.DataFrame(st.session_state.pos, columns=['x', 'y'])
    
    # Update the existing chart
    chart_placeholder.scatter_chart(df, x='x', y='y', height=500, use_container_width=True)
    
    # Control the simulation speed
    time.sleep(0.01)