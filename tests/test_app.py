
import unittest
from app import caption_image
import os

class TestApp(unittest.TestCase):

    def test_caption_image(self):
        # Path to the sample image
        image_path = os.path.join(os.path.dirname(__file__), "sample_image.jpg")

        # Check if the image file exists
        self.assertTrue(os.path.exists(image_path), f"Image file not found at {image_path}")

        # Generate the caption
        caption = caption_image(image_path)

        # Check that the caption is a string and not empty
        self.assertIsInstance(caption, str)
        self.assertGreater(len(caption), 0)

if __name__ == "__main__":
    unittest.main()
