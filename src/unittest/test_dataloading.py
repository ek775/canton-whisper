import unittest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from torch.utils.data import DataLoader
import tempfile
import os
import shutil
import sys

# Add parent directory to path to import the module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.dataloader import load_data

class TestDataLoader(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up after each test method."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    @unittest.skipUnless(os.getenv("RUN_INTEGRATION_TESTS"), "Integration test - requires HF_TOKEN and network access")
    def test_load_data_default_dataset(self):
        """Test that load_data function loads the default dataset from HuggingFace and returns a functional dataloader."""
        # Load the default dataset
        datasets = load_data()
        
        # Verify the function returns a dictionary with expected keys
        self.assertIsInstance(datasets, dict, "load_data should return a dictionary")
        self.assertIn("train", datasets, "datasets should contain 'train' key")
        self.assertIn("validation", datasets, "datasets should contain 'validation' key")
        self.assertIn("test", datasets, "datasets should contain 'test' key")
        
        # Verify datasets are not None and have data
        self.assertIsNotNone(datasets["train"], "train dataset should not be None")
        self.assertIsNotNone(datasets["validation"], "validation dataset should not be None")
        self.assertIsNotNone(datasets["test"], "test dataset should not be None")
        
        # Check that datasets have length (contain data)
        self.assertGreater(len(datasets["train"]), 0, "train dataset should not be empty")
        self.assertGreater(len(datasets["validation"]), 0, "validation dataset should not be empty")
        self.assertGreater(len(datasets["test"]), 0, "test dataset should not be empty")
        
        # Test that we can create a DataLoader from the train dataset
        train_dataset = datasets["train"]
        
        # Create a simple DataLoader
        dataloader = DataLoader(train_dataset, batch_size=2, shuffle=False)
        
        # Verify DataLoader is functional - get one batch
        try:
            batch = next(iter(dataloader))
            self.assertIsNotNone(batch, "DataLoader should return a batch")
            
            # Check batch structure - should have audio data
            # The exact structure depends on the dataset schema
            # Typically HuggingFace audio datasets have 'audio' and 'text' fields
            if isinstance(batch, dict):
                # Check for common audio dataset fields
                has_audio_field = any(key in batch for key in ['audio', 'path', 'file'])
                self.assertTrue(has_audio_field, "Batch should contain audio-related fields")
        except Exception as e:
            self.fail(f"DataLoader failed to iterate: {str(e)}")
    
    def test_dataset_initialization(self):
        """Test dataset can be initialized with valid parameters."""
        pass
    
    @patch('src.dataloader.load_dataset')
    @patch('src.dataloader.os.getenv')
    def test_load_data_mocked(self, mock_getenv, mock_load_dataset):
        """Test load_data function with mocked HuggingFace dataset (no network required)."""
        # Mock the HF_TOKEN
        mock_getenv.return_value = "fake_token"
        
        # Create mock datasets
        mock_train_dataset = MagicMock()
        mock_train_dataset.__len__ = MagicMock(return_value=100)
        mock_train_dataset.__getitem__ = MagicMock(return_value={
            'audio': {'array': np.random.randn(16000), 'sampling_rate': 16000},
            'text': 'sample text'
        })
        
        mock_val_dataset = MagicMock()
        mock_val_dataset.__len__ = MagicMock(return_value=20)
        
        mock_test_dataset = MagicMock()
        mock_test_dataset.__len__ = MagicMock(return_value=30)
        
        # Configure mock to return different datasets for different splits
        def load_dataset_side_effect(dataset_name, split=None, token=None):
            if split == "train":
                return mock_train_dataset
            elif split == "validation":
                return mock_val_dataset
            elif split == "test":
                return mock_test_dataset
        
        mock_load_dataset.side_effect = load_dataset_side_effect
        
        # Call load_data
        datasets = load_data()
        
        # Verify load_dataset was called correctly
        self.assertEqual(mock_load_dataset.call_count, 3, "load_dataset should be called 3 times")
        
        # Verify the correct dataset name and token were used
        calls = mock_load_dataset.call_args_list
        for call in calls:
            args, kwargs = call
            self.assertEqual(args[0], "ASLP-lab/WenetSpeech-Yue", "Should use default dataset name")
            self.assertEqual(kwargs.get('token'), "fake_token", "Should pass the HF token")
        
        # Verify return structure
        self.assertIsInstance(datasets, dict)
        self.assertIn("train", datasets)
        self.assertIn("validation", datasets)
        self.assertIn("test", datasets)
        
        # Verify datasets can be used with DataLoader
        train_dataloader = DataLoader(datasets["train"], batch_size=2)
        self.assertIsNotNone(train_dataloader, "Should be able to create DataLoader from train dataset")
    
    def test_dataset_length(self):
        """Test dataset returns correct length."""
        pass
    
    def test_dataset_getitem(self):
        """Test dataset __getitem__ returns correct data format."""
        pass
    
    def test_dataloader_batch_size(self):
        """Test dataloader returns correct batch sizes."""
        pass
    
    def test_dataloader_collate_function(self):
        """Test custom collate function if implemented."""
        pass
    
    def test_data_preprocessing(self):
        """Test data preprocessing steps are applied correctly."""
        pass
    
    def test_data_augmentation(self):
        """Test data augmentation if implemented."""
        pass
    
    def test_invalid_file_path(self):
        """Test dataset handles invalid file paths appropriately."""
        pass
    
    def test_empty_dataset(self):
        """Test handling of empty datasets."""
        pass
    
    def test_data_type_consistency(self):
        """Test returned tensors have correct dtypes."""
        pass


if __name__ == '__main__':
    unittest.main()