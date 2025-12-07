import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

def calculate_alignment(x_data, y_data, support_positions, allow_lowering=False):
    """
    Calculate alignment for N supports using linear regression.
    """
    x_data = np.array(x_data)
    y_data = np.array(y_data)
    support_positions = np.array(support_positions)
    
    # 1. Use Scipy for regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_data, y_data)
    
    # Calculate R-squared
    r_squared = r_value ** 2

    # 2. Calculate current heights at ALL support positions
    current_h_supports = slope * support_positions + intercept
    
    # 3. Determine target height
    if allow_lowering:
        # Target the average height of the measurements (best fit horizontal)
        target_height = np.mean(y_data)
    else:
        # Find the highest point at the supports to ensure we only ADD shims
        # We look at the fitted line height at support locations, not raw measurements
        target_height = np.max(current_h_supports)
    
    # 4. Calculate shim requirements (Target - Current) for all supports
    shims = target_height - current_h_supports
    
    # Calculate predicted values for the measurement points
    y_pred_original = slope * x_data + intercept
    y_pred_corrected = np.full_like(x_data, target_height)
    
    # Calculate rotation angle
    angle_deg = np.degrees(np.arctan(slope))
    
    # Pack support results into a DataFrame for easy handling
    support_results = pd.DataFrame({
        'Position': support_positions,
        'Current_Ht': current_h_supports,
        'Shim_Required': shims
    })
    
    return {
        'slope': slope,
        'intercept': intercept,
        'target_height': target_height,
        'support_results': support_results,
        'angle_deg': angle_deg,
        'r_squared': r_squared,
        'std_error': std_err,
        'y_pred_original': y_pred_original,
        'y_pred_corrected': y_pred_corrected,
        'x_data': x_data,
        'y_data': y_data
    }

def create_alignment_plot(results):
    """Create interactive plot showing alignment analysis with N supports"""
    
    fig = go.Figure()
    
    # 1. Original measurement points
    fig.add_trace(go.Scatter(
        x=results['x_data'],
        y=results['y_data'],
        mode='markers',
        name='Measured Points',
        marker=dict(size=12, color='#1f77b4', symbol='circle', line=dict(width=1, color='DarkSlateGrey')),
        hovertemplate='Position: %{x:.2f}<br>Height: %{y:.4f}<extra></extra>'
    ))
    
    # 2. Current fitted line
    # Determine range covering measurements AND supports
    all_x = np.concatenate([results['x_data'], results['support_results']['Position'].values])
    min_x, max_x = min(all_x) - 100, max(all_x) + 100
    
    x_range = np.linspace(min_x, max_x, 100)
    y_line = results['slope'] * x_range + results['intercept']
    
    fig.add_trace(go.Scatter(
        x=x_range,
        y=y_line,
        mode='lines',
        name='Current Centerline (Fit)',
        line=dict(color='#d62728', width=2, dash='dash'),
        hovertemplate='Current line<extra></extra>'
    ))
    
    # 3. Target level line
    fig.add_trace(go.Scatter(
        x=x_range,
        y=np.full_like(x_range, results['target_height']),
        mode='lines',
        name='Target Level Line',
        line=dict(color='#2ca02c', width=3),
        hovertemplate='Target height: %{y:.4f}<extra></extra>'
    ))
    
    # 4. Support positions (Current & Target) & Shims
    # Iterate through the support results DataFrame
    sup_df = results['support_results']
    
    # Plot Current Support Heights
    fig.add_trace(go.Scatter(
        x=sup_df['Position'],
        y=sup_df['Current_Ht'],
        mode='markers',
        name='Current Support Ht',
        marker=dict(size=15, color='#ff7f0e', symbol='triangle-up'),
        hovertemplate='Support Pos: %{x}<br>Current: %{y:.4f}<extra></extra>'
    ))

    # Plot Target Support Heights
    fig.add_trace(go.Scatter(
        x=sup_df['Position'],
        y=[results['target_height']] * len(sup_df),
        mode='markers',
        name='Target Support Ht',
        marker=dict(size=15, color='#2ca02c', symbol='triangle-up'),
        hovertemplate='Support Pos: %{x}<br>Target: %{y:.4f}<extra></extra>'
    ))
    
    # Draw vertical lines for Shims
    for _, row in sup_df.iterrows():
        pos = row['Position']
        curr_h = row['Current_Ht']
        shim = row['Shim_Required']
        
        if abs(shim) > 1e-5: # Only draw if there is a shim
            # Draw line
            fig.add_trace(go.Scatter(
                x=[pos, pos],
                y=[curr_h, results['target_height']],
                mode='lines',
                name=f'Shim at {pos}',
                line=dict(color='purple', width=2),
                showlegend=False,
                hovertemplate=f'Pos: {pos}<br>Shim: {shim:.4f}<extra></extra>'
            ))
            
            # Add annotation for shim size
            fig.add_annotation(
                x=pos,
                y=(curr_h + results['target_height']) / 2,
                text=f"{shim:+.3f}",
                showarrow=False,
                xanchor="left",
                xshift=10,
                font=dict(color="purple")
            )

    fig.update_layout(
        title='Beam Alignment Analysis',
        xaxis_title='Position (mm)',
        yaxis_title='Height (mm)',
        hovermode='closest',
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def main():
    st.set_page_config(page_title="Chamber Alignment", layout="wide")
    
    # --- HEADER INFORMATION ---
    st.title("🔧 Straight Vacuum Chamber Alignment Calculator")
    st.markdown("### Vertical Alignment Analysis Using Least Squares Method")
    
    # --- SIDEBAR: Configuration & Info ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # 1. Support Positions Input
        st.subheader("Support Locations")
        st.info("Add or remove supports in the table below.")
        
        if 'support_config' not in st.session_state:
            # Default to 2 supports
            st.session_state.support_config = pd.DataFrame([
                {'Support Position (X)': 0.0},
                {'Support Position (X)': 1000.0}
            ])

        edited_supports = st.data_editor(
            st.session_state.support_config,
            num_rows="dynamic",
            use_container_width=True,
            key="support_editor"
        )
        
        # Extract support positions
        support_positions = edited_supports['Support Position (X)'].dropna().values
        support_positions = np.sort(support_positions) # Ensure they are sorted

        st.divider()

        st.subheader("Constraints")
        allow_lowering = st.checkbox(
            "Allow lowering supports",
            value=False,
            help="Uncheck to ensure we only ADD shims (Target height = Highest support)"
        )
        
        st.markdown("---")
        
        # --- DEVELOPER INFO ---
        with st.expander("ℹ️ About Developer", expanded=True):
            st.markdown("""
            **Thanapong Phimsen** *Accelerator Physicist* **Accelerator Development Section** SPS-II Technology Development Division  
            
            **SLRI** (Synchrotron Light Research Institute)
            """)

    # --- MAIN AREA: Data Input ---
    st.header("1️⃣ Measurement Data Entry")
    
    # Initialize session state for measurements
    if 'measurement_data' not in st.session_state:
        st.session_state.measurement_data = pd.DataFrame([
            {'Position (X)': 0.0, 'Height (Y)': 10.0},
            {'Position (X)': 500.0, 'Height (Y)': 10.0},
            {'Position (X)': 1000.0, 'Height (Y)': 10.0}
        ])

    # Tabs for data entry
    tab1, tab2, tab3 = st.tabs(["📋 Paste from Excel", "📁 Upload File", "✏️ Manual Entry"])
    
    # TAB 1: Paste
    with tab1:
        pasted_data = st.text_area("Paste Excel data (Position <tab> Height):", height=150)
        if st.button("📥 Import Pasted Data", type="primary"):
            if pasted_data.strip():
                try:
                    lines = [line.strip() for line in pasted_data.strip().split('\n') if line.strip()]
                    data_rows = []
                    for line in lines:
                        parts = line.split('\t') if '\t' in line else line.split()
                        if len(parts) >= 2:
                            try:
                                data_rows.append({'Position (X)': float(parts[0]), 'Height (Y)': float(parts[1])})
                            except ValueError: continue
                    if data_rows:
                        st.session_state.measurement_data = pd.DataFrame(data_rows)
                        st.success(f"Imported {len(data_rows)} points.")
                        st.rerun()
                except Exception as e: st.error(f"Error: {e}")

    # TAB 2: Upload
    with tab2:
        uploaded_file = st.file_uploader("Upload Excel/CSV", type=['xlsx', 'xls', 'csv'])
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                st.dataframe(df.head(3))
                c1, c2 = st.columns(2)
                x_col = c1.selectbox("X Column", df.columns)
                y_col = c2.selectbox("Y Column", df.columns, index=1 if len(df.columns)>1 else 0)
                if st.button("Import File"):
                    st.session_state.measurement_data = pd.DataFrame({
                        'Position (X)': df[x_col], 'Height (Y)': df[y_col]
                    }).dropna()
                    st.rerun()
            except Exception as e: st.error(f"Error: {e}")

    # TAB 3: Manual / Editor
    with tab3:
        if st.button("Load Example Data"):
            st.session_state.measurement_data = pd.DataFrame({
                'Position (X)': [0, 250, 500, 750, 1000],
                'Height (Y)': [10.05, 10.12, 10.18, 10.25, 10.32]
            })
            st.rerun()
        
        st.session_state.measurement_data = st.data_editor(
            st.session_state.measurement_data,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True
        )
    
    st.markdown("---")

    # --- CALCULATION ---
    if st.button("🔍 Calculate Alignment", type="primary", use_container_width=True):
        
        # Validation
        x_data = st.session_state.measurement_data['Position (X)'].values
        y_data = st.session_state.measurement_data['Height (Y)'].values
        valid_indices = ~np.isnan(x_data) & ~np.isnan(y_data)
        x_data, y_data = x_data[valid_indices], y_data[valid_indices]

        if len(x_data) < 2:
            st.error("Need at least 2 measurement points.")
            return
        if len(support_positions) == 0:
            st.error("Please add at least one support position in the Sidebar.")
            return

        # Run Calculation
        results = calculate_alignment(x_data, y_data, support_positions, allow_lowering)
        
        # --- RESULTS DISPLAY ---
        st.header("2️⃣ Analysis Results")
        
        # Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current Slope", f"{results['slope']:.6f}")
        m2.metric("Tilt Angle", f"{results['angle_deg']:.4f}°")
        m3.metric("Fit Quality (R²)", f"{results['r_squared']:.4f}")
        m4.metric("Std Error", f"{results['std_error']:.4f}")

        if results['r_squared'] < 0.7:
            st.warning("⚠️ Low Linearity detected. Check for beam curvature.")

        # Shim Table (Better for many supports)
        st.subheader("📋 Shim Plan Table")
        
        # Format the dataframe for display
        display_df = results['support_results'].copy()
        display_df['Action'] = display_df['Shim_Required'].apply(
            lambda x: "ADD" if x > 0.001 else ("REMOVE" if x < -0.001 else "OK")
        )
        display_df['Shim Amount (mm)'] = display_df['Shim_Required'].abs().round(3)
        display_df['Current Height'] = display_df['Current_Ht'].round(3)
        
        # Style the dataframe
        st.dataframe(
            display_df[['Position', 'Current Height', 'Action', 'Shim Amount (mm)']],
            use_container_width=True,
            hide_index=True
        )

        # Visual Cards (For quick visual, limited to first 4 or similar, or all if feasible)
        st.subheader("🔩 Visual Summary")
        
        # Create a dynamic grid
        cols = st.columns(min(len(support_positions), 4)) # Max 4 columns wide
        
        for idx, row in results['support_results'].iterrows():
            # Calculate which column to put this in (wrapping)
            col_idx = idx % 4
            if idx > 0 and idx % 4 == 0:
                cols = st.columns(min(len(support_positions) - idx, 4))
            
            with cols[col_idx]:
                with st.container(border=True):
                    st.markdown(f"**Pos: {row['Position']:.0f}**")
                    shim = row['Shim_Required']
                    if shim > 0.001:
                        st.markdown(f"### :green[+{shim:.3f}]")
                        st.caption("Shim to Add")
                    elif shim < -0.001:
                        color = "red" if allow_lowering else "orange"
                        st.markdown(f"### :{color}[{shim:.3f}]")
                        st.caption("Remove" if allow_lowering else "Cannot Remove")
                    else:
                        st.markdown("### :grey[0.000]")
                        st.caption("No Change")

        # Plot
        st.plotly_chart(create_alignment_plot(results), use_container_width=True)

if __name__ == "__main__":
    main()