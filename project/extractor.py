import fitz  # PyMuPDF
import os
from PIL import Image
import io
from pathlib import Path
import json
from collections import Counter

class PDFContentExtractor:
    """
    PDF Content Extractor - Separates text, images, and meaningful vector graphics
    """
    
    def __init__(self, pdf_path, output_dir="pdf_extracted"):
        """
        Initialize PDF content extractor
        
        Args:
            pdf_path: Path to input PDF file
            output_dir: Directory to save extracted content
        """
        self.pdf_path = pdf_path
        self.output_dir = Path(output_dir)
        self.pdf_name = Path(pdf_path).stem
        
        # Create output directories
        self.text_dir = self.output_dir / "text"
        self.images_dir = self.output_dir / "images"
        self.vectors_dir = self.output_dir / "vectors"
        
        for dir in [self.text_dir, self.images_dir, self.vectors_dir]:
            dir.mkdir(parents=True, exist_ok=True)
        
        self.doc = fitz.open(pdf_path)
        self.extraction_results = []
    
    def extract_text(self, page, page_num):
        """Extract text from a page"""
        text = page.get_text()
        
        # Save text to file
        text_file = self.text_dir / f"{self.pdf_name}_page_{page_num}.txt"
        with open(text_file, 'w', encoding='utf-8') as f:
            f.write(text)
        
        return text.strip(), str(text_file)
    
    def extract_images(self, page, page_num):
        """Extract images from a page and save them"""
        image_list = page.get_images()
        saved_images = []
        
        for img_index, img in enumerate(image_list):
            try:
                # Get image data
                xref = img[0]
                pix = fitz.Pixmap(self.doc, xref)
                
                # Convert to PIL Image
                if pix.n - pix.alpha < 4:  # GRAY or RGB
                    img_data = pix.tobytes("png")
                else:  # CMYK
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                    img_data = pix.tobytes("png")
                
                # Save image
                img_path = self.images_dir / f"{self.pdf_name}_page_{page_num}_img_{img_index}.png"
                img = Image.open(io.BytesIO(img_data))
                img.save(img_path)
                
                saved_images.append(str(img_path))
                pix = None
                
            except Exception as e:
                print(f"Error extracting image {img_index} from page {page_num}: {e}")
        
        return saved_images
    
    def has_useful_vectors(self, page):
        """
        Check if page has useful vector graphics (not just simple lines/bullets)
        Returns True if complex vectors are present
        """
        drawings = page.get_drawings()
        
        if not drawings:
            return False
        
        # Get page dimensions
        page_rect = page.rect
        page_area = page_rect.width * page_rect.height
        
        # Analyze drawing complexity
        complex_elements = 0
        total_vector_area = 0
        unique_shapes = set()
        has_curves = False
        has_filled_shapes = False
        large_rectangles = 0
        
        for item in drawings:
            rect = item.get('rect', fitz.Rect())
            area = abs(rect.width * rect.height)
            total_vector_area += area
            
            # Check for filled shapes
            if item.get('fill'):
                has_filled_shapes = True
            
            # Analyze drawing items
            if 'items' in item:
                shape_signature = []
                for subitem in item['items']:
                    cmd = subitem[0]
                    shape_signature.append(cmd)
                    
                    if cmd in ['c', 'qu']:  # Curves
                        has_curves = True
                        complex_elements += 1
                    elif cmd == 're':  # Rectangle
                        if len(subitem) > 1:
                            rect = subitem[1]
                            width = abs(rect.width)
                            height = abs(rect.height)
                            # Large rectangles (potential tables/diagrams)
                            if width > 50 and height > 50:
                                large_rectangles += 1
                                complex_elements += 1
                            # Medium rectangles that aren't bullets
                            elif width > 30 or height > 30:
                                if not (width < 10 or height < 10):  # Not a line
                                    complex_elements += 1
                
                # Track unique shape patterns
                unique_shapes.add(tuple(shape_signature))
        
        # Calculate vector coverage ratio
        vector_coverage = total_vector_area / page_area if page_area > 0 else 0
        
        # Decision criteria for useful vectors:
        # 1. Has curves (likely diagrams/charts)
        if has_curves and complex_elements > 2:
            return True
        
        # 2. Has multiple large rectangles (likely tables/structured content)
        if large_rectangles >= 2:
            return True
        
        # 3. Has filled shapes with significant coverage
        if has_filled_shapes and vector_coverage > 0.1:
            return True
        
        # 4. Many unique complex shapes (likely diagram)
        if len(unique_shapes) > 5 and complex_elements > 5:
            return True
        
        # 5. Significant vector coverage with complexity
        if vector_coverage > 0.2 and complex_elements > 3:
            return True
        
        return False
    
    def extract_vectors(self, page, page_num):
        """
        Extract vector graphics along with text and images (as they may be related)
        Creates a screenshot of the page highlighting vectors
        """
        if not self.has_useful_vectors(page):
            return None
        
        try:
            # Get the full page as image (with text, images, and vectors)
            mat = fitz.Matrix(2, 2)  # 2x zoom for better quality
            pix = page.get_pixmap(matrix=mat, alpha=False)
            
            # Convert to PIL Image
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Check if the page has meaningful content (not just white/background)
            if self.is_mostly_background(img):
                return None
            
            # Auto-crop unnecessary white space while keeping all content
            img = self.auto_crop_image(img)
            
            # Save the page with vectors (includes text/images for context)
            vector_path = self.vectors_dir / f"{self.pdf_name}_page_{page_num}_vectors.png"
            img.save(vector_path)
            
            return str(vector_path)
            
        except Exception as e:
            print(f"Error extracting vectors from page {page_num}: {e}")
            return None
    
    def is_mostly_background(self, img, threshold=0.95):
        """
        Check if image is mostly background color (white or uniform color)
        Returns True if more than threshold of pixels are background
        """
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Sample pixels to find most common color (likely background)
        pixels = img.load()
        width, height = img.size
        
        # Sample grid of pixels
        sample_points = []
        step = max(1, min(width, height) // 50)  # Sample every 50th pixel
        
        for x in range(0, width, step):
            for y in range(0, height, step):
                sample_points.append(pixels[x, y])
        
        # Find most common color (background)
        from collections import Counter
        color_counts = Counter(sample_points)
        bg_color, bg_count = color_counts.most_common(1)[0]
        
        # Count pixels similar to background
        tolerance = 30  # Color difference tolerance
        bg_pixels = 0
        total_sampled = len(sample_points)
        
        for color in sample_points:
            diff = sum(abs(color[i] - bg_color[i]) for i in range(3))
            if diff <= tolerance:
                bg_pixels += 1
        
        # Check if mostly background
        bg_ratio = bg_pixels / total_sampled if total_sampled > 0 else 1
        return bg_ratio > threshold
    
    def auto_crop_image(self, img, padding=20):
        """
        Auto-crop white or background color from image
        More conservative to avoid cutting important content
        """
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Get image dimensions
        width, height = img.size
        pixels = img.load()
        
        # Find the most common edge color (likely background)
        edge_pixels = []
        # Sample from all edges
        for x in range(width):
            edge_pixels.append(pixels[x, 0])  # Top edge
            edge_pixels.append(pixels[x, height-1])  # Bottom edge
        for y in range(height):
            edge_pixels.append(pixels[0, y])  # Left edge
            edge_pixels.append(pixels[width-1, y])  # Right edge
        
        # Find most common edge color
        color_counts = Counter(edge_pixels)
        bg_color, _ = color_counts.most_common(1)[0]
        
        # Find bounding box of non-background content
        left, top, right, bottom = width, height, 0, 0
        
        threshold = 25  # Increased tolerance for background variation
        
        # Scan for content boundaries
        for x in range(width):
            for y in range(height):
                pixel = pixels[x, y]
                # Check if pixel is different from background
                diff = sum(abs(pixel[i] - bg_color[i]) for i in range(3))
                if diff > threshold:
                    left = min(left, x)
                    right = max(right, x)
                    top = min(top, y)
                    bottom = max(bottom, y)
        
        # Apply padding and ensure valid crop boundaries
        left = max(0, left - padding)
        top = max(0, top - padding)
        right = min(width, right + padding)
        bottom = min(height, bottom + padding)
        
        # Only crop if we found valid content area
        # and it's not too small (avoid over-cropping)
        min_size = 50
        if (right - left > min_size and bottom - top > min_size and
            left < right and top < bottom):
            return img.crop((left, top, right, bottom))
        return img
    
    def process_pdf(self):
        """Process entire PDF and extract all content"""
        print(f"Processing PDF: {self.pdf_path}")
        print(f"Total pages: {len(self.doc)}\n")
        
        for page_num in range(len(self.doc)):
            print(f"Processing page {page_num + 1}...")
            page = self.doc[page_num]
            
            page_result = {
                "page": page_num + 1,
                "text": None,
                "text_file": None,
                "images": [],
                "vectors": None
            }
            
            # 1. Extract text
            text, text_file = self.extract_text(page, page_num + 1)
            page_result["text"] = text[:200] + "..." if len(text) > 200 else text
            page_result["text_file"] = text_file
            
            # 2. Extract images
            images = self.extract_images(page, page_num + 1)
            page_result["images"] = images
            
            # 3. Extract vectors if present
            vector_path = self.extract_vectors(page, page_num + 1)
            if vector_path:
                page_result["vectors"] = vector_path
                print(f"  - Vectors: Found useful vectors (tables/diagrams/charts)")
            else:
                print(f"  - Vectors: No significant vectors (filtered out simple lines/bullets)")
            
            self.extraction_results.append(page_result)
            
            # Print summary for this page
            print(f"  - Text: {len(text)} characters")
            print(f"  - Images: {len(images)} found")
            print(f"  - Vectors: {'Yes' if vector_path else 'No'}")
            print()
        
        self.doc.close()
        return self.extraction_results
    
    def save_summary(self):
        """Save extraction summary to JSON file"""
        summary_file = self.output_dir / f"{self.pdf_name}_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(self.extraction_results, f, indent=2, ensure_ascii=False)
        print(f"Summary saved to: {summary_file}")
        return summary_file
    
    def print_results(self):
        """Print extraction results"""
        print("\n" + "="*60)
        print("EXTRACTION COMPLETE")
        print("="*60)
        
        for result in self.extraction_results:
            print(f"\nPage {result['page']}:")
            print(f"  Text file: {result['text_file']}")
            print(f"  Text preview: {result['text'][:100]}..." if result['text'] else "  No text")
            
            if result['images']:
                print(f"  Images ({len(result['images'])}):")
                for img in result['images']:
                    print(f"    - {img}")
            else:
                print("  No images")
            
            if result['vectors']:
                print(f"  Vectors: {result['vectors']}")
            else:
                print("  No significant vectors")


# Example usage
def extract_pdf(pdf_path, output_dir):
    
    # Create extractor instance
    extractor = PDFContentExtractor(pdf_path, output_dir)
    
    # Process the PDF
    results = extractor.process_pdf()
    
    # Save summary
    extractor.save_summary()
    
    return results


if __name__ == "__main__":
    # Install required packages:
    # pip install PyMuPDF pillow
    
    # Replace with your PDF file path
    pdf_file = "pdf/lam2.pdf"
    output_dir = "extracted_content/first"
    
    if os.path.exists(pdf_file):
        results = extract_pdf(pdf_file, output_dir)
    else:
        print(f"Please provide a valid PDF file path. Current path '{pdf_file}' not found.")
        print("\nExample usage:")
        print("  extractor = PDFContentExtractor('path/to/your.pdf')")
        print("  results = extractor.process_pdf()")
        print("  extractor.save_summary()")