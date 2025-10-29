import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import Huber

import os
import tensorflow as tf
import random

# WORKS STILL GOOD , BUT I CAN DO SOME TRY SIDES, KEEP THIS MODEL


# Set random seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


class QueueDelayPredictor:
    def __init__(self, sequence_length=10, batch_size=32, epochs=10, patience=10, seed=42, delta=1.0):
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.model = None
        self.scalers = {}  # Dictionary to store scalers for each feature
        self.delta = delta  # Parameter for Huber loss

        # Set random seed for reproducibility
        self.seed = seed
        set_seeds(self.seed)

    def load_data(self, file_path):
        df = pd.read_csv(file_path)
        print(f"Loaded data with shape: {df.shape}")
        return df

    # method for scaling the training samples
    def preprocess_data(self, df, training_only=False, train_indices=None):

        # adding some features

        # Add interpacket_gap feature to the dataset
        df['interpacket_gap'] = df.groupby('simulation_id')['arrival_time'].diff().fillna(0)


        # Create a copy to avoid modifying the original DataFrame
        processed_df = df.copy()

        # Scale features
        features = ['arrival_rate', 'arrival_time', 'interpacket_gap']
        # Determine which storing to use for fitting scalers
        if training_only and train_indices is not None:
            fit_df = df.iloc[train_indices]  # obtaining a part of the dataset based on the train indices
        else:
            fit_df = df

        # Apply scaling only on training samples
        for feature in features:
            scaler = MinMaxScaler()
            # Fit on training storing only or all storing depending on training_only
            scaler.fit(fit_df[[feature]])

            # Transform all training storing
            processed_df[f'{feature}_scaled'] = scaler.transform(df[[feature]])
            self.scalers[feature] = scaler

        # Scale target
        target_scaler = MinMaxScaler()

        # Fit on training storing only or all storing depending on training_only
        target_scaler.fit(fit_df[['queue_delay']])

        # Transform all storing
        processed_df['queue_delay_scaled'] = target_scaler.transform(df[['queue_delay']])
        self.scalers['queue_delay'] = target_scaler

        # processed_df : dataset scaled

        return processed_df

    # method to create the sequence
    def create_sequences(self, df_scaled, pad_sequences=True):

        X, y = [], []

        # Process sequences grouped by simulation_id
        for sim_id, group in df_scaled.groupby('simulation_id'):
            group_reset = group.reset_index(drop=True)

            # Apply padding if needed
            if pad_sequences:
                # Create padding sequences using the first row values repeated which is the start of the simulation
                pad_rows = []
                first_row = group_reset.iloc[0].copy()

                for i in range(self.sequence_length - 1):
                    pad_row = first_row.copy()
                    # Setting arrival_time and interpacket_gap to 10 for padding which is the start of the simulation
                    pad_row['arrival_time_scaled'] = 0
                    pad_row['interpacket_gap_scaled'] = 10
                    pad_rows.append(pad_row)

                # Create padded dataframe by concatenating padding with original group
                if pad_rows:
                    pad_df = pd.DataFrame(pad_rows)     # creating a padding df
                    group_padded = pd.concat([pad_df, group_reset]).reset_index(drop=True)  # concatenating padding rows with the original df
                else:
                    group_padded = group_reset
            else:
                group_padded = group_reset

            # Create sequences for this simulation
            features = ['arrival_rate_scaled', 'arrival_time_scaled', 'interpacket_gap_scaled']

            # sliding window approach [storing points 1-5] → predict point 6, [storing points 2-6] → predict point 7, etc.
            for i in range(len(group_padded) - self.sequence_length):
                X.append(group_padded[features].iloc[i:i + self.sequence_length].values)
                y.append(group_padded['queue_delay_scaled'].iloc[i + self.sequence_length])

        return np.array(X), np.array(y)

    def split_data(self, df, train_ratio=0.8, val_ratio=0.1):
       # method to split storing, grouping simulations and

        # Get unique simulation IDs from the dataset
        sim_ids = df['simulation_id'].unique()
        np.random.shuffle(sim_ids)  # Shuffle for randomness

        # Calculate split indices
        n_sims = len(sim_ids)
        train_idx = int(n_sims * train_ratio)
        val_idx = train_idx + int(n_sims * val_ratio)

        # Split the simulation IDs using the split indices
        train_sims = sim_ids[:train_idx]
        val_sims = sim_ids[train_idx:val_idx]
        test_sims = sim_ids[val_idx:]

        # Get indices for each split
        train_indices = df[df['simulation_id'].isin(train_sims)].index   # useful for doing the scaling only on the training set
        val_indices = df[df['simulation_id'].isin(val_sims)].index
        test_indices = df[df['simulation_id'].isin(test_sims)].index

        # Process storing with scalers fit only on training storing, pass the flag
        df_processed = self.preprocess_data(df, training_only=True, train_indices=train_indices)

        # Create sequences, setting the flag in the method to True
        X, y = self.create_sequences(df_processed)

        # Get the sequence indices that correspond to our splits
        train_seq_indices = []
        val_seq_indices = []
        test_seq_indices = []

        sequence_sim_ids = []
        current_idx = 0

        # Track which simulation each sequence belongs to
        for sim_id, group in df_processed.groupby('simulation_id'):
            seq_count = max(0, len(group) - self.sequence_length)
            if sim_id in train_sims:
                train_seq_indices.extend(range(current_idx, current_idx + seq_count))
            elif sim_id in val_sims:
                val_seq_indices.extend(range(current_idx, current_idx + seq_count))
            else:  # test
                test_seq_indices.extend(range(current_idx, current_idx + seq_count))

            current_idx += seq_count
            sequence_sim_ids.extend([sim_id] * seq_count)

        # Extract the sequences for each split
        X_train = X[train_seq_indices]
        y_train = y[train_seq_indices]

        X_val = X[val_seq_indices]
        y_val = y[val_seq_indices]

        X_test = X[test_seq_indices]
        y_test = y[test_seq_indices]

        split_data = {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'sequence_sim_ids': sequence_sim_ids
        }

        return split_data

    def build_model(self, input_shape):
        # Set seed for layer initialization
        tf.random.set_seed(self.seed)

        # Create a custom learning rate scheduler
        initial_learning_rate = 0.001  # Start with standard Adam default
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=100,
            decay_rate=0.9,
            staircase=True)

        # Use Adam optimizer with custom learning rate
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

        model = Sequential()

        # First LSTM layer with return sequences for stacking
        model.add(LSTM(64, activation='relu', return_sequences=True,
                       input_shape=input_shape,
                       kernel_regularizer=tf.keras.regularizers.l2(0.001)))  # Add L2 regularization

        # Second LSTM layer
        model.add(LSTM(32, activation='relu',
                       kernel_regularizer=tf.keras.regularizers.l2(0.001)))  # Add L2 regularization

        # Add a Dense layer before output for more expressivity
        model.add(Dense(16, activation='relu'))

        # Output layer
        model.add(Dense(1))

        # Compile model with custom optimizer and adjusted delta for Huber loss
        model.compile(optimizer=optimizer, loss=Huber(delta=1.0))  # Increased delta for Huber loss

        self.model = model
        return model

    def train_model(self, X_train, y_train, X_val, y_val):
        if self.model is None:
            self.build_model(X_train.shape[1:])

        # Create TensorFlow datasets for better performance
        batch_size = 32  # Explicit batch size

        # Create datasets with proper batching and prefetching
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(buffer_size=10000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        # Calculate steps per epoch for more frequent updates
        steps_per_epoch = len(X_train) // batch_size // 10  # Evaluate 10 times per epoch
        validation_steps = len(X_val) // batch_size // 10

        # Callbacks for early stopping and model checkpointing
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.patience,
            restore_best_weights=True
        )

        # Add learning rate monitoring callback
        lr_callback = tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: 0.001 * (0.90 ** epoch)
        )

        # Add ReduceLROnPlateau to reduce learning rate when model plateaus
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )

        # Train model with datasets instead of numpy arrays
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=self.epochs,
            steps_per_epoch=steps_per_epoch,  # More frequent evaluation
            validation_steps=validation_steps,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )

        return history

    def evaluate_model(self, X_test, y_test):
        y_pred_scaled = self.model.predict(X_test)

        # Inverse transform the predictions
        y_pred = self.scalers['queue_delay'].inverse_transform(y_pred_scaled)
        y_test_orig = self.scalers['queue_delay'].inverse_transform(y_test.reshape(-1, 1))

        # Calculate metrics
        mse = mean_squared_error(y_test_orig, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_orig, y_pred)
        r2 = r2_score(y_test_orig, y_pred)

        # Create a mask for values

        mask = y_test_orig > 0

        # Compute absolute percentage error for all entries
        ape = np.abs((y_test_orig - y_pred) / y_test_orig)

        # Replace entries where y_test_orig is 0 (or not > 0) with np.nan
        ape_filtered = np.where(mask, ape, np.nan)

        # Compute MAPE only on the non-NaN (i.e. valid) entries
        mape = np.nanmean(ape_filtered) * 100

        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }

        return metrics, y_test_orig, y_pred

    # method for plotting the results of the analysis - change with the dash lines
    def plot_results(self, y_true, y_pred, title='Model Predictions vs Actual Values'):
        plt.figure(figsize=(12, 6))

        # Plot only a subset
        max_points = 1000
        if len(y_true) > max_points:
            step = len(y_true) // max_points
            y_true_plot = y_true[::step]
            y_pred_plot = y_pred[::step]
        else:
            y_true_plot = y_true
            y_pred_plot = y_pred

        plt.plot(y_true_plot, label='Actual')
        plt.plot(y_pred_plot, label='Predicted')
        plt.title(title)
        plt.xlabel('Sample')
        plt.ylabel('Queue Delay')
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_history(self, history):

        plt.figure(figsize=(10, 6))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Training History')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend()
        plt.tight_layout()
        plt.show()


def experiment_with_sequence_lengths(df, sequence_lengths=[5, 10], delta=1.0, seed=42):

    results = {}

    # evaluating two values of sequence_lengths
    for seq_len in sequence_lengths:
        print(f"\n{'=' * 50}")
        print(f"Training model with sequence length: {seq_len}")
        print(f"{'=' * 50}")

        # Initialize predictor with current sequence length and Huber delta
        predictor = QueueDelayPredictor(sequence_length=seq_len, seed=seed, delta=delta)

        # Split storing using simulation-aware splitting
        split_data = predictor.split_data(df)

        # Build and train model
        predictor.build_model(split_data['X_train'].shape[1:])
        history = predictor.train_model(
            split_data['X_train'], split_data['y_train'],
            split_data['X_val'], split_data['y_val']
        )

        # Evaluate model
        metrics, y_test_orig, y_pred = predictor.evaluate_model(
            split_data['X_test'], split_data['y_test']
        )

        # Store results
        results[seq_len] = {
            'metrics': metrics,
            'history': history,
            'predictor': predictor
        }

        # Plot results
        predictor.plot_history(history)
        predictor.plot_results(
            y_test_orig.flatten(), y_pred.flatten(),
            title=f'Sequence Length {seq_len}: Predictions vs Actual'
        )

        print(f"Metrics for sequence length {seq_len}:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")

    # Compare results
    print("\n" + "=" * 50)
    print("Comparison of Different Sequence Lengths")
    print("=" * 50)

    # Print comparison table
    metric_names = list(results[sequence_lengths[0]]['metrics'].keys())

    print(f"{'Sequence Length':<15}", end="")
    for metric in metric_names:
        print(f"{metric:<15}", end="")
    print()

    for seq_len in sequence_lengths:
        print(f"{seq_len:<15}", end="")
        for metric in metric_names:
            value = results[seq_len]['metrics'][metric]
            print(f"{value:<15.6f}", end="")
        print()

    # Find best sequence length based on RMSE (you can change this to another metric if needed)
    best_seq_len = min(sequence_lengths, key=lambda x: results[x]['metrics']['RMSE'])
    print(f"\nBest sequence length based on RMSE: {best_seq_len}")

    return results, best_seq_len

# make a function to collect the result as a csv files

def main():
    # Set seed for reproducibility, same weights
    set_seeds(42)

    # Load storing
    file_path = 'merged_queue_simulations_partial.csv'
    df = pd.read_csv(file_path)
    print(f"Loaded data with shape: {df.shape}")

    # Run experiments with different sequence lengths
    sequence_lengths = [10, 20, 25]
    delta = 1.0  # Delta parameter for Huber loss
    results, best_seq_len = experiment_with_sequence_lengths(df, sequence_lengths, delta)

    # Train final model with best sequence length
    print(f"\n{'=' * 50}")
    print(f"Training final model with best sequence length: {best_seq_len}")
    print(f"{'=' * 50}")

    final_predictor = QueueDelayPredictor(sequence_length=best_seq_len,
                                          epochs=100,  # More epochs for final model
                                          patience=15,
                                          delta=delta)  # Using the same delta for Huber loss

    # Split storing
    split_data = final_predictor.split_data(df)

    # Build and train model
    final_predictor.build_model(split_data['X_train'].shape[1:])
    history = final_predictor.train_model(
        split_data['X_train'], split_data['y_train'],
        split_data['X_val'], split_data['y_val']
    )

    # Evaluate model
    metrics, y_test_orig, y_pred = final_predictor.evaluate_model(
        split_data['X_test'], split_data['y_test']
    )

    # Plot results
    final_predictor.plot_history(history)
    final_predictor.plot_results(
        y_test_orig.flatten(), y_pred.flatten(),
        title=f'Final Model (Sequence Length {best_seq_len}): Predictions vs Actual'
    )

    print(f"Final model metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.6f}")


if __name__ == '__main__':
    main()