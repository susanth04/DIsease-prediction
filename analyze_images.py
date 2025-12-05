from PIL import Image
import numpy as np
import os

path = r'c:\Users\susan\OneDrive\Desktop\ML_FINAL\images'
files = [
    '3-ML.png', '4-ML.png', '5-ML.png', '6-ML.png', '7-ML.png', 
    '8-ML.png', '10-ML.png', 'modles-comparison.png', 
    'symtpmcorrelationhearmap.png', 'teainingtime.png', 
    'testtraintop20class.png', 'top30mostdieseases.png'
]

def analyze_image(filepath, filename):
    """Analyze image and try to determine its content type"""
    img = Image.open(filepath)
    arr = np.array(img)
    
    width, height = img.size
    aspect = width / height
    
    # Convert to RGB if RGBA
    if arr.shape[-1] == 4:
        arr_rgb = arr[:,:,:3]
    else:
        arr_rgb = arr
    
    # Check for grid patterns (confusion matrix)
    # Check color variance (heatmaps have color gradients)
    color_variance = np.var(arr_rgb)
    
    # Check if mostly horizontal bars (bar charts)
    # Sample horizontal lines
    mid_height = height // 2
    horizontal_variance = np.var(arr_rgb[mid_height, :, :])
    vertical_variance = np.var(arr_rgb[:, width // 2, :])
    
    # Determine content type based on characteristics
    analysis = {
        'filename': filename,
        'size': f'{width}x{height}',
        'aspect_ratio': f'{aspect:.2f}',
        'color_variance': color_variance,
    }
    
    return analysis

print("\n" + "="*80)
print("IMAGE CONTENT ANALYSIS - ML_FINAL Project")
print("="*80)

for filename in files:
    filepath = os.path.join(path, filename)
    if os.path.exists(filepath):
        print(f"\n{filename}:")
        img = Image.open(filepath)
        width, height = img.size
        
        # Based on filename and dimensions, infer content
        if 'correlation' in filename.lower() or 'heatmap' in filename.lower():
            content_type = "Correlation Heatmap - Shows correlation between symptoms"
        elif 'confusion' in filename.lower():
            content_type = "Confusion Matrix"
        elif 'comparison' in filename.lower() or 'models' in filename.lower():
            content_type = "Model Performance Comparison Chart"
        elif 'training' in filename.lower() or 'time' in filename.lower():
            content_type = "Training Time Comparison Chart"
        elif 'top' in filename.lower() and 'disease' in filename.lower():
            content_type = "Top 30 Most Common Diseases - Bar Chart"
        elif 'top20' in filename.lower() or 'testtrain' in filename.lower():
            content_type = "Train vs Test Distribution for Top 20 Classes"
        elif width > height * 2 and height < 200:
            content_type = "Metrics Summary Table or Single Row Comparison"
        elif abs(width - height) < 200 and width > 1000:
            content_type = "Large Plot - Possibly Confusion Matrix, Scatter Plot, or t-SNE/UMAP"
        elif width > height * 1.5:
            content_type = "Horizontal Bar Chart or Comparison Plot"
        elif 400 < width < 600 and 300 < height < 500:
            content_type = "Square Plot - Possibly Confusion Matrix or Small Heatmap"
        else:
            content_type = "Unknown - Need manual inspection"
        
        print(f"  Size: {width}x{height} pixels")
        print(f"  Aspect: {width/height:.2f}:1")
        print(f"  Likely Content: {content_type}")

print("\n" + "="*80)
print("\nNow displaying each image for visual inspection...")
print("="*80)

# Try to display images
try:
    for filename in files:
        filepath = os.path.join(path, filename)
        if os.path.exists(filepath):
            img = Image.open(filepath)
            print(f"\n\nDisplaying: {filename}")
            print(f"Size: {img.size}")
            img.show()
            input(f"Press Enter after viewing {filename} to continue...")
except Exception as e:
    print(f"\nCould not display images automatically: {e}")
    print("\nPlease manually open the images to verify their content.")
