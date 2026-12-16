# Reza Masoudian
# 27/01/2025



import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


class TrainingVisualizer:
    """Simple visualizer for metalens model training progress."""

    def plot_component_losses(self, history, save_dir=None):
        """Plot individual loss components over training."""
        plt.figure(figsize=(10, 5))

        # Amplitude loss
        plt.subplot(121)
        plt.plot(history['train_amp_loss'], label='Train', color= '#6646FF')
        plt.plot(history['val_amp_loss'], label='Validation', color= '#FB33DB')
        plt.xlabel('Epoch')
        plt.ylabel('Amplitude Loss')
        plt.title('Amplitude Loss History')
        plt.legend()
        plt.grid(True)

        # Phase loss
        plt.subplot(122)
        plt.plot(history['train_phase_loss'], label='Train', color= '#6646FF')
        plt.plot(history['val_phase_loss'], label='Validation', color= '#FB33DB')
        plt.xlabel('Epoch')
        plt.ylabel('Phase Loss')
        plt.title('Phase Loss History')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        if save_dir:  # Save if directory is provided
            plt.savefig(f'{save_dir}/component_losses.png', bbox_inches='tight', dpi=300)
        plt.show()

    def phase_components_to_angle(self, phase_components):
        """
        Convert sine and cosine components to phase angle.
        
        Args:
            phase_components: Array with shape (..., 2) containing [sin, cos] values
            
        Returns:
            Phase angle in radians (0 to 2π)
        """
        sin_val = phase_components[:, 0]
        cos_val = phase_components[:, 1]
        
        # Use arctan2 to get angle in correct quadrant
        phase = np.arctan2(sin_val, cos_val)
        
        # Ensure phase is in [0, 2π] range
        phase = np.where(phase < 0, phase + 2 * np.pi, phase)
        
        return phase

    def plot_phase_coverage(self, phase_pred, phase_true=None, save_dir=None):
        """
        Visualize phase coverage of predictions.
        
        Args:
            phase_pred: Predicted phase values or phase components [sin, cos]
            phase_true: Optional true phase values for comparison
        """
        plt.figure(figsize=(8, 4))
        
        # Handle phase prediction format - convert components to angles if needed
        if isinstance(phase_pred, np.ndarray) and phase_pred.ndim == 2 and phase_pred.shape[1] == 2:
            # If input is phase components [sin, cos]
            phase_angles = self.phase_components_to_angle(phase_pred)
        else:
            # If input is already phase angles
            phase_angles = phase_pred
        
        # Plot histogram of predicted phases
        plt.hist(phase_angles % (2*np.pi), bins=50, alpha=0.6, label='Predicted', color= '#007C89')

        # If true values provided, plot them too
        if phase_true is not None:
            plt.hist(phase_true, bins=50, alpha=0.8, label='True', color= '#CA6C0F')
        
        plt.xlabel('Phase (radians)')
        plt.ylabel('Count')
        plt.title('Phase Coverage Distribution')
        plt.legend()
        plt.grid(True)
        if save_dir:
            plt.savefig(f'{save_dir}/phase_coverage.png', bbox_inches='tight', dpi=300)
        plt.show()

    def plot_transmission_efficiency(self, amp_pred, amp_true=None, save_dir=None):
        """
        Visualize transmission efficiency distribution.
        
        Args:
            amp_pred: Predicted amplitude values (0 to 1)
            amp_true: Optional true amplitude values for comparison
        """
        plt.figure(figsize=(8, 4))
        
        # Plot histogram of predicted amplitudes
        plt.hist(amp_pred, bins=50, alpha=0.6, label='Predicted', range=(0, 1), color= '#007C89')
        
        # If true values provided, plot them too
        if amp_true is not None:
            plt.hist(amp_true, bins=50, alpha=0.8, label='True', range=(0, 1), color= '#CA6C0F')
        
        plt.xlabel('Transmission Amplitude')
        plt.ylabel('Count')
        plt.title(f'Transmission Efficiency\nMean: {np.mean(amp_pred):.3f}')
        plt.legend()
        plt.grid(True)
        if save_dir:
            plt.savefig(f'{save_dir}/transmission_efficiency.png', bbox_inches='tight', dpi=300)
        plt.show()
    

    def plot_learning_rate(self, history, save_dir=None):
        """Plot learning rate schedule."""
        plt.figure(figsize=(10, 5))
        plt.plot(history['learning_rate'], label='Learning Rate', color="#6646FF")
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.yscale('log')  # Use log scale for better visualization
        plt.grid(True)
        if save_dir:
            plt.savefig(f'{save_dir}/learning_rate.png', bbox_inches='tight', dpi=300)
        plt.show()
    

    def plot_gap_phase_relationship(self, gap_sizes, phase_pred, phase_true, save_dir=None):
        """
        Visualize the relationship between gap size and phase.
        
        Args:
            gap_sizes: Gap sizes in nm
            phase_pred: Predicted phase values (angles or components)
            phase_true: True phase values
        """
        plt.figure(figsize=(10, 6))
        
        # Convert phase components to angles if needed
        if isinstance(phase_pred, np.ndarray) and phase_pred.ndim == 2 and phase_pred.shape[1] == 2: 
            # If input is phase components [sin, cos]
            phase_angles = self.phase_components_to_angle(phase_pred)
        else:
            # If input is already phase angles
            phase_angles = phase_pred
            
        # Sort by gap size for better visualization
        sort_idx = np.argsort(gap_sizes) # Get the indices and sort them based on the corresponding values. For example, gap_sizes = [30, 10, 50, 20] --> Then np.argsort(gap_sizes) would return: [1, 3, 0, 2]
        sorted_gaps = gap_sizes[sort_idx]
        sorted_phase_pred = phase_angles[sort_idx]
        sorted_phase_true = phase_true[sort_idx]
        
        # Plot true and predicted phases vs gap size
        plt.scatter(sorted_gaps, sorted_phase_true, label='True Phase', alpha=0.8, marker='o', color= '#CA6C0F')
        plt.scatter(sorted_gaps, sorted_phase_pred % (2*np.pi), label='Predicted Phase', alpha=0.6, marker='x', color= '#007C89')
        
        plt.xlabel('Gap Size (nm)')
        plt.ylabel('Phase (radians)')
        plt.title('Gap Size vs. Phase Relationship')
        plt.legend()
        plt.grid(True)
        
        
        
        if save_dir:
            plt.savefig(f'{save_dir}/gap_phase_relationship.png', bbox_inches='tight', dpi=300)
        plt.show()


    
    def plot_height_phase_relationship(self, heights, phase_pred, phase_true, save_dir=None):
        """
        Visualize the relationship between height and phase.
    
        Args:
            heights: Height values in nm
            phase_pred: Predicted phase values (angles or components)
            phase_true: True phase values
            save_dir: Optional directory to save the figure
        """
        plt.figure(figsize=(10, 6))
    
        # Convert phase components to angles if needed
        if isinstance(phase_pred, np.ndarray) and phase_pred.ndim == 2 and phase_pred.shape[1] == 2:
            # If input is phase components [sin, cos]
            phase_angles = self.phase_components_to_angle(phase_pred)
        else:
            # If input is already phase angles
            phase_angles = phase_pred
        
        # Sort by height for better visualization
        sort_idx = np.argsort(heights)
        sorted_heights = heights[sort_idx]
        sorted_phase_pred = phase_angles[sort_idx]
        sorted_phase_true = phase_true[sort_idx]
    
        # Plot true and predicted phases vs height
        plt.scatter(sorted_heights, sorted_phase_true, label='True Phase', alpha=0.8, marker='o', color='#CA6C0F')
        plt.scatter(sorted_heights, sorted_phase_pred % (2*np.pi), label='Predicted Phase', alpha=0.6, marker='x', color='#007C89')
    
        plt.xlabel('Height (nm)')
        plt.ylabel('Phase (radians)')
        plt.title('Height vs. Phase Relationship')
        plt.legend()
        plt.grid(True)
    
        if save_dir:
            plt.savefig(f'{save_dir}/height_phase_relationship.png', bbox_inches='tight', dpi=300)
        plt.show()


    def plot_phase_components(self, phase_components, phase_true=None, save_dir=None):
        """
        Visualize predicted sin and cos components of phase.
    
        Args:
            phase_components: Tensor with shape (..., 2) containing [sin, cos] values
            phase_true: Optional true phase values for comparison
        """
        plt.figure(figsize=(10, 8))
    
        # Extract sin and cos components
        sin_pred = phase_components[:, 0]
        cos_pred = phase_components[:, 1]
    
        # Plot sine and cosine components
        plt.subplot(221)
        plt.hist(sin_pred, bins=30, alpha=1, label='Sine Component', color='#FB33DB')
        plt.xlabel('Sine Value')
        plt.ylabel('Count')
        plt.title('Distribution of Sine Component')
        plt.grid(True)
    
        plt.subplot(222)
        plt.hist(cos_pred, bins=30, alpha=1, label='Cosine Component', color='#7474bd')
        plt.xlabel('Cosine Value')
        plt.ylabel('Count')
        plt.title('Distribution of Cosine Component')
        plt.grid(True)
    
        # Plot distribution on unit circle
        plt.subplot(223)
        plt.plot(np.cos(np.linspace(0, 2*np.pi, 100)), 
                np.sin(np.linspace(0, 2*np.pi, 100)), 
                color='#BEBEBE', linestyle='--', label='Unit Circle')
        plt.scatter(cos_pred, sin_pred, alpha=0.8, s=10, color='#CA6C0F')
        plt.xlabel('Cosine Component')
        plt.ylabel('Sine Component')
        plt.title('Phase Components on Unit Circle')
        plt.grid(True)
        plt.axis('equal')
    
        # Calculate and plot resulting phase distribution
        plt.subplot(224)
        phase_angles = self.phase_components_to_angle(phase_components)
    
        plt.hist(phase_angles, bins=30, alpha=0.6, label='Predicted', color= '#007C89')
        if phase_true is not None:
            plt.hist(phase_true, bins=30, alpha=0.8, label='True', color= '#CA6C0F')
    
        plt.xlabel('Phase (radians)')
        plt.ylabel('Count')
        plt.title('Derived Phase Distribution')
        plt.legend()
        plt.grid(True)
    
        plt.tight_layout()
        if save_dir:
            plt.savefig(f'{save_dir}/phase_components.png', bbox_inches='tight', dpi=300)
        plt.show()




    def plot_phase_prediction_comparison(self, phase_true, phase_pred, save_dir=None, save_csv=False):
        """
        Create a comparison plot of true vs predicted phase values using sine/cosine representation.
        This approach handles the circular nature of phase data properly.

        Args:
            phase_true: True phase values (in radians)
            phase_pred: Predicted phase values (in radians) or [sin, cos] components
            save_dir: Optional directory to save the figure
            save_csv: If True, saves phase data to CSV file (default: False)
    
        Returns:
            tuple: (mae, rmse, r2) metrics calculated in sine/cosine space
        """
        plt.figure(figsize=(12, 10))
    
        # Convert angles to sine/cosine representation if they aren't already
        if isinstance(phase_pred, np.ndarray) and phase_pred.ndim == 2 and phase_pred.shape[1] == 2:
            # Input is already in [sin, cos] format
            sin_pred = phase_pred[:, 0]
            cos_pred = phase_pred[:, 1]
            # Calculate angles for scatter plot
            phase_pred_angles = np.arctan2(sin_pred, cos_pred)
            # Ensure phase is in [0, 2π] range
            phase_pred_angles = np.where(phase_pred_angles < 0, 
                                     phase_pred_angles + 2 * np.pi, 
                                     phase_pred_angles)
        else:
            # Convert angles to sine/cosine
            sin_pred = np.sin(phase_pred)
            cos_pred = np.cos(phase_pred)
            phase_pred_angles = phase_pred
    
        # Convert true phase to sine/cosine
        sin_true = np.sin(phase_true)
        cos_true = np.cos(phase_true)
    
        # Calculate metrics in sine/cosine space
        # Euclidean distance on unit circle for each point
        point_errors = np.sqrt((cos_pred - cos_true)**2 + (sin_pred - sin_true)**2)
        
        # Mean Absolute Error (in sine/cosine space)
        mae = np.mean(point_errors)
    
        # Root Mean Square Error (in sine/cosine space)
        rmse = np.sqrt(np.mean(point_errors**2))
    
        # Calculate R-squared
        ss_res = np.sum(point_errors**2)
        # Total sum of squares (proportional to variance of the true values)
        cos_true_mean = np.mean(cos_true)
        sin_true_mean = np.mean(sin_true)
        ss_tot = np.sum((cos_true - cos_true_mean)**2 + (sin_true - sin_true_mean)**2) # Used exactly the formula in the commented-out code, above, but there are two sine/cosine terms
        r2 = 1 - (ss_res / ss_tot)
    
        # Create the main plot (angle space for easy interpretation)
        plt.subplot(221)
        scatter = plt.scatter(phase_true, phase_pred_angles, c=point_errors, alpha=1, s=50, cmap='viridis')
    
        # Add perfect prediction line
        min_val = 0
        max_val = 2*np.pi
        plt.plot([min_val, max_val], [min_val, max_val], color='#a90505', linestyle='--', label='Perfect Prediction')
    

    
        plt.xlabel('True Phase (radians)')
        plt.ylabel('Predicted Phase (radians)')
        plt.title('True vs. Predicted Phase')
        plt.grid(True)
        plt.colorbar(scatter, label='Error in sine/cosine space')
    
        
        
        # Plot in sine/cosine space (unit circle)
        plt.subplot(222)
        # Draw the unit circle
        theta = np.linspace(0, 2*np.pi, 100)
        plt.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3, label='Unit Circle')
    
        # Plot true and predicted points
        plt.scatter(cos_true, sin_true, label='True', alpha=0.5, s=30)
        plt.scatter(cos_pred, sin_pred, label='Predicted', alpha=0.5, s=30)
    
        # Draw lines connecting true and predicted points to visualize errors
        for i in range(min(len(cos_true), 100)):  # Limit to 100 lines for clarity
            plt.plot([cos_true[i], cos_pred[i]], [sin_true[i], sin_pred[i]], 'gray', alpha=0.2) # Syntax: plt.plot([x1, x2], [y1, y2]) --> This connect the two point (x1,y1), and (x2,y2) with a line
        
        plt.xlabel('Cosine Component')
        plt.ylabel('Sine Component')
        plt.title('Phase Representation in Sine/Cosine Space')
        plt.grid(True)
        plt.axis('equal')
        plt.legend()
    
        
        
        # Histogram of errors
        plt.subplot(223)
        plt.hist(point_errors, bins=30, alpha=0.7)
        plt.axvline(mae, color='r', linestyle='--', label=f'MAE: {mae:.4f}') # axvline: draws a vertical dashed line at the value of x= mae 
        plt.xlabel('Error Magnitude in Sine/Cosine Space')
        plt.ylabel('Count')
        plt.title('Distribution of Prediction Errors')
        plt.legend()
        plt.grid(True)
    
        
        
        # Angular error distribution
        plt.subplot(224)
        # Calculate angular difference (handling circular wrapping properly)
        angular_diff = np.arccos(np.clip(cos_true*cos_pred + sin_true*sin_pred, -1.0, 1.0))
        plt.hist(angular_diff, bins=30, alpha=0.7)
        plt.axvline(np.mean(angular_diff), color='r', linestyle='--', 
                    label=f'Mean Angular Error: {np.mean(angular_diff):.4f} rad')
        plt.xlabel('Angular Difference (radians)')
        plt.ylabel('Count')
        plt.title('Distribution of Angular Errors')
        plt.legend()
        plt.grid(True)
    
        plt.tight_layout()
        if save_dir:
            plt.savefig(f'{save_dir}/phase_comparison.png', bbox_inches='tight', dpi=300)
        
        # Save phase data to CSV if requested
        if save_dir and save_csv:
        
            # Create dictionary with all relevant data
            data_dict = {
                'true_phase': phase_true,
                'predicted_phase': phase_pred_angles,
                'true_sine': sin_true,
                'true_cosine': cos_true,
                'predicted_sine': sin_pred,
                'predicted_cosine': cos_pred,
            }
        
            # Create DataFrame and save to CSV
            phase_df = pd.DataFrame(data_dict)
            csv_path = os.path.join(save_dir, 'phase_prediction_data.csv')
            phase_df.to_csv(csv_path, index=False)
            print(f"Phase data saved to {csv_path}")
        
        plt.show()

        return mae, rmse, r2
    
    