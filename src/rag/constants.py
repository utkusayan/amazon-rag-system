"""
Shared constants for RAG system.
Centralized definitions to avoid duplication across modules.
"""

# ==============================================================================
# ASPECT KEYWORDS
# Keywords for detecting aspect-specific queries (comfort, fit, durability, etc.)
# Used by both query_router.py and review_retriever.py
# ==============================================================================
ASPECT_KEYWORDS = {
    'comfort': [
        'comfortable', 'comfy', 'cushion', 'support', 'soft', 'cozy', 
        'padded', 'arch support', 'uncomfortable', 'hurt', 'pain'
    ],
    'fit': [
        'fit', 'fits', 'fitting', 'size', 'sizing', 'tight', 'loose', 
        'snug', 'roomy', 'true to size', 'runs small', 'runs large', 
        'runs big', 'narrow', 'wide', 'too small', 'too big'
    ],
    'durability': [
        'durable', 'durability', 'lasting', 'sturdy', 'quality', 'well made',
        'falls apart', 'broke', 'worn out', 'holds up', 'long lasting',
        'cheap quality', 'fell apart', 'ripped', 'tore'
    ],
    'style': [
        'stylish', 'look', 'looks', 'beautiful', 'cute', 'elegant', 
        'fashion', 'pretty', 'ugly', 'design', 'aesthetic', 'modern'
    ],
    'value': [
        'value', 'worth', 'money', 'cheap', 'expensive', 'affordable', 
        'overpriced', 'bargain', 'deal', 'price', 'cost'
    ],
    'material': [
        'material', 'fabric', 'leather', 'cotton', 'synthetic', 'texture', 
        'thin', 'thick', 'breathable', 'soft material', 'rough'
    ],
    'color': [
        'color', 'colour', 'shade', 'faded', 'vibrant', 'dull', 
        'matches picture', 'as pictured', 'different color'
    ],
    'waterproof': [
        'waterproof', 'water resistant', 'water proof', 'rain', 'wet', 
        'moisture', 'keeps dry', 'leaked'
    ],
    'warmth': [
        'warm', 'warmth', 'cold', 'winter', 'insulated', 'insulation', 
        'cozy', 'freezing', 'keeps warm'
    ],
}

# ==============================================================================
# FAQ KEYWORDS
# Keywords for detecting FAQ-type queries
# Expanded with comprehensive coverage for e-commerce queries
# ==============================================================================
FAQ_KEYWORDS = {
    # Question starters
    'how': ['how to', 'how do i', 'how can i', 'how does', 'how long', 'how much', 'how many'],
    'what': ['what is', 'what are', 'what does', 'what about', 'what if', 'what happens'],
    'when': ['when can', 'when do', 'when should', 'when will', 'when does'],
    'where': ['where is', 'where can', 'where do', 'where does'],
    'why': ['why is', 'why do', 'why should', 'why can\'t', 'why won\'t'],
    'can': ['can i', 'can you', 'can we', 'can they'],
    
    # Policy keywords
    'policy': [
        'return policy', 'refund policy', 'shipping policy', 'warranty', 'warranty policy',
        'exchange policy', 'cancellation policy', 'privacy policy', 'terms of service',
        'terms and conditions', 'satisfaction guarantee', 'price match', 'price guarantee'
    ],
    
    # Help keywords
    'help': ['help me', 'need help', 'can you help', 'assist me', 'support', 'assistance'],
    
    # General inquiry keywords
    'general': ['tell me about', 'explain', 'information about', 'details about', 'more info'],
    
    # Order-related keywords
    'order': [
        'my order', 'order status', 'order tracking', 'cancel order', 'change order',
        'modify order', 'order number', 'order confirmation', 'order history',
        'past orders', 'reorder', 'order problem', 'missing order', 'wrong order'
    ],
    
    # Shipping keywords
    'shipping': [
        'shipping', 'delivery', 'ship to', 'delivery time', 'shipping cost',
        'free shipping', 'express shipping', 'shipping options', 'international shipping',
        'delivery date', 'estimated delivery', 'shipping address', 'change address'
    ],
    
    # Payment keywords
    'payment': [
        'payment', 'pay', 'credit card', 'debit card', 'paypal', 'gift card',
        'payment method', 'payment options', 'billing', 'invoice', 'receipt',
        'payment failed', 'payment declined', 'charge', 'promo code', 'coupon',
        'discount code', 'gift code'
    ],
    
    # Account keywords
    'account': [
        'account', 'my account', 'login', 'sign in', 'sign up', 'register',
        'password', 'forgot password', 'reset password', 'profile', 'settings',
        'preferences', 'notifications', 'email preferences', 'delete account'
    ],
    
    # Size and fit keywords (for FAQ guidance, not product-specific)
    'size': [
        'size guide', 'size chart', 'sizing help', 'how to measure', 'measure myself',
        'shoe size', 'clothing size', 'conversion chart', 'size conversion'
    ],
    
    # Product care keywords
    'care': [
        'how to clean', 'wash instructions', 'care instructions', 'washing',
        'cleaning tips', 'maintain', 'maintenance', 'store', 'storage'
    ],
    
    # Return and refund keywords
    'return': [
        'return', 'refund', 'exchange', 'send back', 'return label', 'return shipping',
        'refund status', 'refund process', 'money back', 'return request'
    ],
    
    # Gift keywords
    'gift': [
        'gift', 'gift wrap', 'gift receipt', 'gift message', 'gift options',
        'send as gift', 'gift return', 'gift card balance'
    ],
    
    # Security keywords
    'security': [
        'secure', 'security', 'safe', 'safety', 'fraud', 'scam', 'phishing',
        'suspicious', 'unauthorized', 'protect', 'privacy'
    ]
}

# ==============================================================================
# PRODUCT SEARCH KEYWORDS
# Keywords that indicate product search intent
# ==============================================================================
PRODUCT_KEYWORDS = [
    'find', 'search', 'looking for', 'need', 'want', 'buy', 'purchase',
    'show me', 'recommend', 'suggest', 'best', 'cheap', 'affordable',
    'under', 'less than', 'within', 'budget'
]

# ==============================================================================
# EXPERIENCE PATTERNS
# Regex patterns for detecting experience-based questions (should search reviews)
# ==============================================================================
EXPERIENCE_PATTERNS = [
    r'\b(?:is|are)\s+(?:it|they|these|this|the)\s+\w+\?',  # "is it comfortable?"
    r'\b(?:does|do)\s+(?:it|they|these|this|the)\s+\w+',  # "does it run small?"
    r'\bhow\s+(?:is|are|does|do)\s+(?:the|it|they)',  # "how is the fit?"
    r'\bwhat\s+(?:is|are)\s+(?:the|it|they)\s+(?:\w+\s+)?like',  # "what is the quality like?"
    r'\b(?:anyone|anybody)\s+(?:know|tried|used|bought)',  # "anyone tried this?"
    r'\bhas\s+anyone',  # "has anyone experienced..."
    r'\b(?:people|customers|reviewers?)\s+(?:say|think|feel)',  # "what do people say about..."
    r'\breal\s+(?:experience|review|opinion)',  # "real experience with..."
    r'\bhonest\s+(?:review|opinion)',  # "honest review of..."
    r'\bworth\s+(?:it|buying|the\s+(?:money|price))',  # "is it worth buying?"
    r'\b(?:true|actual)\s+to\s+size',  # "is it true to size?"
    r'\bruns?\s+(?:small|large|big|tight|loose)',  # "does it run small?"
    r'\bholds?\s+up',  # "does it hold up?"
    r'\blast\s+(?:long|well)',  # "does it last long?"
]

# ==============================================================================
# COMPARISON KEYWORDS
# Keywords for detecting product comparison queries
# ==============================================================================
COMPARISON_KEYWORDS = [
    'compare', 'comparison', 'versus', 'vs', 'vs.', 'or',
    'better', 'worse', 'difference', 'between', 'which one',
    'which is', 'which are', 'prefer', 'alternative'
]

# ==============================================================================
# CREATIVE KEYWORDS
# Keywords for outfit/styling queries
# ==============================================================================
CREATIVE_KEYWORDS = [
    'outfit', 'look', 'style', 'wear with', 'pair with', 'match with',
    'coordinate', 'fashion', 'dress up', 'dress down', 'casual', 'formal',
    'create a look', 'put together', 'combine'
]

# ==============================================================================
# OUT-OF-SCOPE PRODUCT CATEGORIES  
# Products that are NOT available in this store (Clothing/Shoes/Jewelry only)
# ==============================================================================
OUT_OF_SCOPE_KEYWORDS = [
    # Electronics & Tech
    'laptop', 'computer', 'phone', 'smartphone', 'tablet', 'ipad', 'iphone',
    'tv', 'television', 'monitor', 'camera', 'headphone', 'earphone', 'airpod',
    'speaker', 'electronics', 'technological', 'technology', 'tech', 'gaming',
    'console', 'playstation', 'xbox', 'nintendo', 'keyboard', 'mouse', 'printer',
    # Appliances
    'refrigerator', 'washing machine', 'dryer', 'microwave', 'oven', 'stove',
    'dishwasher', 'vacuum', 'air conditioner', 'heater', 'appliance',
    # Furniture
    'furniture', 'sofa', 'couch', 'table', 'desk', 'chair', 'bed', 'mattress',
    'bookshelf', 'cabinet', 'dresser',
    # Food & Grocery
    'food', 'grocery', 'snack', 'drink', 'beverage', 'ingredient',
    # Other categories
    'book', 'movie', 'music', 'tool', 'hardware', 'automotive', 'car part',
    'garden', 'plant', 'pet food', 'toy', 'video game'
]

# ==============================================================================
# FAQ RESPONSES
# Comprehensive FAQ responses for common e-commerce questions
# Expanded with 20+ categories for thorough customer support coverage
# ==============================================================================
FAQ_RESPONSES = {
    # ===== OUT OF SCOPE =====
    'out_of_scope': (
        "🏪 **Store Specialization**\n\n"
        "I'm your shopping assistant for **Clothing, Shoes & Jewelry**!\n\n"
        "Unfortunately, I can't help with that product category. "
        "But I'd love to help you find:\n\n"
        "• 👗 **Clothing & Apparel** - Dresses, shirts, pants, jackets, activewear\n"
        "• 👟 **Footwear** - Sneakers, boots, sandals, heels, athletic shoes\n"
        "• 💎 **Jewelry & Accessories** - Necklaces, rings, watches, bags, belts\n\n"
        "Is there anything in fashion or accessories I can help you find today?"
    ),
    
    # ===== RETURNS & REFUNDS =====
    'return': (
        "📦 **Return Policy**\n\n"
        "• Returns accepted within **30 days** of purchase\n"
        "• Items must be unused, unworn, and in original packaging with tags attached\n"
        "• Free return shipping for defective or incorrect items\n"
        "• Standard return shipping fee: $5.99 (deducted from refund)\n"
        "• Refunds processed within 5-7 business days after we receive the item\n\n"
        "**To initiate a return:**\n"
        "1. Go to 'Your Orders' in your account\n"
        "2. Select the item and click 'Return or Replace'\n"
        "3. Print the prepaid return label\n"
        "4. Ship the item within 14 days"
    ),
    
    'refund': (
        "💰 **Refund Information**\n\n"
        "• Refunds are processed to the original payment method\n"
        "• Credit card refunds: 5-10 business days\n"
        "• Debit card refunds: 5-10 business days\n"
        "• PayPal refunds: 3-5 business days\n"
        "• Gift card refunds: Immediate (new gift card issued)\n\n"
        "**Refund Status:** Track your refund in 'Your Orders' → 'Refund Status'"
    ),
    
    'exchange': (
        "🔄 **Exchange Policy**\n\n"
        "• Exchanges available within 30 days of purchase\n"
        "• Same item in different size/color: Free exchange\n"
        "• Different item: Process as return + new order\n"
        "• Exchange shipping: Free for size/color exchanges\n\n"
        "**To exchange:** Go to 'Your Orders' → Select item → 'Return or Replace' → Choose exchange option"
    ),
    
    # ===== SHIPPING & DELIVERY =====
    'shipping': (
        "🚚 **Shipping Options & Times**\n\n"
        "• **Free Standard Shipping:** Orders over $25 (5-7 business days)\n"
        "• **Standard Shipping:** $5.99 (5-7 business days)\n"
        "• **Express Shipping:** $12.99 (2-3 business days)\n"
        "• **Next-Day Delivery:** $19.99 (order by 2 PM)\n"
        "• **Prime Members:** Free 2-day shipping on eligible items\n\n"
        "📍 **Delivery Areas:** We ship to all 50 US states, Puerto Rico, and select international destinations."
    ),
    
    'international_shipping': (
        "🌍 **International Shipping**\n\n"
        "• Available to 100+ countries\n"
        "• Delivery time: 7-21 business days\n"
        "• Shipping cost: Calculated at checkout based on destination and weight\n"
        "• Customs/duties: May apply and are buyer's responsibility\n"
        "• Tracking: Available for all international orders\n\n"
        "⚠️ **Note:** Some items may not be eligible for international shipping due to regulations."
    ),
    
    'track': (
        "📍 **Order Tracking**\n\n"
        "**Track your order:**\n"
        "1. Visit 'Your Orders' in your account\n"
        "2. Click 'Track Package' next to your order\n"
        "3. View real-time tracking updates\n\n"
        "**Tracking email:** A tracking number is sent via email once your order ships.\n\n"
        "**No tracking updates?** Allow 24-48 hours after shipping for tracking to update. "
        "If no updates after 3 days, contact customer service."
    ),
    
    'delivery': (
        "📬 **Delivery Information**\n\n"
        "• Orders ship within 1-2 business days\n"
        "• Delivery attempts: Up to 3 attempts made\n"
        "• Safe place delivery: Leave instructions in delivery preferences\n"
        "• Signature required: For orders over $100\n"
        "• Weekend delivery: Available in select areas\n\n"
        "**Missed delivery?** Package held at local carrier facility for 7 days for pickup."
    ),
    
    # ===== PAYMENT & BILLING =====
    'payment': (
        "💳 **Payment Methods**\n\n"
        "We accept:\n"
        "• Credit Cards: Visa, Mastercard, American Express, Discover\n"
        "• Debit Cards: All major bank cards\n"
        "• Digital Wallets: PayPal, Amazon Pay, Apple Pay, Google Pay\n"
        "• Gift Cards: Amazon gift cards (can be combined with other payment)\n"
        "• Buy Now, Pay Later: Affirm, Klarna (on orders $50+)\n\n"
        "🔒 All transactions are secured with 256-bit SSL encryption."
    ),
    
    'payment_problem': (
        "⚠️ **Payment Issues**\n\n"
        "**Payment declined?** Common reasons:\n"
        "• Insufficient funds\n"
        "• Incorrect card details (check expiry date, CVV)\n"
        "• Bank fraud protection triggered\n"
        "• Billing address mismatch\n\n"
        "**Solutions:**\n"
        "1. Verify card details are correct\n"
        "2. Contact your bank to authorize the transaction\n"
        "3. Try a different payment method\n"
        "4. Clear browser cache and try again"
    ),
    
    'promo_code': (
        "🎫 **Promo Codes & Discounts**\n\n"
        "**To apply a promo code:**\n"
        "1. Add items to cart\n"
        "2. Go to checkout\n"
        "3. Enter code in 'Promo Code' field\n"
        "4. Click 'Apply'\n\n"
        "**Promo code rules:**\n"
        "• One promo code per order\n"
        "• Cannot be combined with other offers (unless stated)\n"
        "• Some exclusions may apply\n"
        "• Codes are case-sensitive"
    ),
    
    'gift_card': (
        "🎁 **Gift Cards**\n\n"
        "**To use a gift card:**\n"
        "1. Go to 'Your Account' → 'Gift Cards'\n"
        "2. Enter the claim code\n"
        "3. Balance is added to your account\n\n"
        "**Gift card details:**\n"
        "• Never expires\n"
        "• Can be combined with other payment methods\n"
        "• Check balance at 'Your Account' → 'Gift Card Balance'\n"
        "• Cannot be redeemed for cash (except where required by law)"
    ),
    
    # ===== ACCOUNT & PROFILE =====
    'account': (
        "👤 **Account Management**\n\n"
        "**Your Account includes:**\n"
        "• Order history and tracking\n"
        "• Saved addresses and payment methods\n"
        "• Wishlists and saved items\n"
        "• Communication preferences\n"
        "• Account security settings\n\n"
        "**Access:** Click 'Your Account' in the top menu or visit the account page."
    ),
    
    'password': (
        "🔐 **Password Help**\n\n"
        "**Forgot password?**\n"
        "1. Click 'Sign In'\n"
        "2. Select 'Forgot Password'\n"
        "3. Enter your email address\n"
        "4. Check email for reset link (valid for 24 hours)\n"
        "5. Create new password\n\n"
        "**Password requirements:**\n"
        "• Minimum 8 characters\n"
        "• Include uppercase, lowercase, and numbers\n"
        "• Avoid common words or personal info"
    ),
    
    'delete_account': (
        "🗑️ **Delete Account**\n\n"
        "**To close your account:**\n"
        "1. Go to 'Your Account' → 'Account Settings'\n"
        "2. Select 'Close Account'\n"
        "3. Complete verification\n\n"
        "**Before closing:**\n"
        "• Use any remaining gift card balance\n"
        "• Download order history for your records\n"
        "• Cancel active subscriptions\n\n"
        "⚠️ Account closure is permanent and cannot be undone."
    ),
    
    # ===== PRODUCT INFORMATION =====
    'warranty': (
        "🛡️ **Warranty Information**\n\n"
        "**Standard warranty:**\n"
        "• Most products: Manufacturer's warranty (varies by brand)\n"
        "• Electronics: 1-year limited warranty\n"
        "• Clothing/Shoes: 30-day quality guarantee\n\n"
        "**Extended warranty:**\n"
        "• Available for electronics and appliances\n"
        "• 2-year and 3-year options at checkout\n"
        "• Covers accidental damage and defects\n\n"
        "**Warranty claims:** Contact customer service with proof of purchase."
    ),
    
    'size_guide': (
        "📏 **Size Guide & Measurements**\n\n"
        "**How to find your size:**\n"
        "1. Check the product's size chart (on product page)\n"
        "2. Measure yourself using a flexible tape\n"
        "3. Compare with the size chart\n\n"
        "**Measurement tips:**\n"
        "• **Chest:** Measure around fullest part\n"
        "• **Waist:** Measure around natural waistline\n"
        "• **Hips:** Measure around fullest part\n"
        "• **Foot:** Stand on paper, trace outline, measure longest point\n\n"
        "💡 **Tip:** Read customer reviews for fit feedback (runs large/small)."
    ),
    
    'care': (
        "🧹 **Product Care Instructions**\n\n"
        "**Clothing:**\n"
        "• Check care label before washing\n"
        "• Wash similar colors together\n"
        "• Turn inside out for prints/embellishments\n\n"
        "**Shoes:**\n"
        "• Use shoe trees to maintain shape\n"
        "• Clean with appropriate materials (leather cleaner, suede brush)\n"
        "• Allow to air dry naturally\n\n"
        "**Jewelry:**\n"
        "• Store separately to prevent scratching\n"
        "• Remove before swimming or showering\n"
        "• Clean with soft cloth"
    ),
    
    'authenticity': (
        "✅ **Product Authenticity**\n\n"
        "**Our guarantee:**\n"
        "• All products are 100% authentic\n"
        "• Sourced directly from brands or authorized distributors\n"
        "• Money-back guarantee if proven counterfeit\n\n"
        "**How to verify:**\n"
        "• Check for official brand tags and packaging\n"
        "• Verify serial numbers with manufacturer\n"
        "• Report suspicious items to customer service"
    ),
    
    # ===== SUPPORT & CONTACT =====
    'contact': (
        "📞 **Contact Customer Service**\n\n"
        "**Phone:** 1-888-280-4331 (24/7 support)\n"
        "**Email:** support@amazon.com (response within 24 hours)\n"
        "**Live Chat:** Available on website (24/7)\n"
        "**Social Media:** @AmazonHelp on Twitter\n\n"
        "**Best times to call:** Tuesdays and Wednesdays 10 AM - 2 PM (shortest wait times)"
    ),
    
    'feedback': (
        "📝 **Leave Feedback**\n\n"
        "**Product review:**\n"
        "1. Go to 'Your Orders'\n"
        "2. Find the product\n"
        "3. Click 'Write a product review'\n\n"
        "**Seller feedback:**\n"
        "1. Go to 'Your Orders'\n"
        "2. Click 'Leave seller feedback'\n\n"
        "**Website feedback:**\n"
        "Use the 'Feedback' button at the bottom of any page."
    ),
    
    # ===== ORDER MANAGEMENT =====
    'cancel_order': (
        "❌ **Cancel an Order**\n\n"
        "**To cancel:**\n"
        "1. Go to 'Your Orders'\n"
        "2. Find the order\n"
        "3. Click 'Cancel items'\n"
        "4. Select items and reason\n"
        "5. Confirm cancellation\n\n"
        "**Note:** Orders can only be cancelled before shipping. "
        "If already shipped, you'll need to return the item after delivery.\n\n"
        "**Refund:** Processed within 3-5 business days after cancellation."
    ),
    
    'order_status': (
        "📋 **Order Status Guide**\n\n"
        "**Status meanings:**\n"
        "• **Order Placed:** Payment confirmed, preparing for shipment\n"
        "• **Processing:** Order being picked and packed\n"
        "• **Shipped:** Order handed to carrier\n"
        "• **Out for Delivery:** Arriving today\n"
        "• **Delivered:** Successfully delivered\n"
        "• **Exception:** Issue with delivery (contact support)\n\n"
        "**Check status:** 'Your Orders' → Select order → View status"
    ),
    
    'missing_order': (
        "❓ **Missing or Lost Order**\n\n"
        "**Package marked delivered but not received?**\n\n"
        "1. Check all possible delivery locations (porch, garage, neighbors)\n"
        "2. Wait 24 hours (sometimes marked delivered early)\n"
        "3. Check with household members\n"
        "4. Contact local carrier with tracking number\n\n"
        "**Still missing after 48 hours?**\n"
        "Contact customer service for a replacement or refund.\n"
        "We'll investigate and resolve within 5 business days."
    ),
    
    # ===== SECURITY & PRIVACY =====
    'security': (
        "🔒 **Security & Privacy**\n\n"
        "**Your security matters:**\n"
        "• 256-bit SSL encryption on all pages\n"
        "• PCI-compliant payment processing\n"
        "• Two-factor authentication available\n"
        "• Secure login monitoring\n\n"
        "**Protect yourself:**\n"
        "• Never share your password\n"
        "• Use unique passwords\n"
        "• Enable two-factor authentication\n"
        "• Report suspicious emails to stop-spoofing@amazon.com"
    ),
    
    'fraud': (
        "🚨 **Report Fraud or Suspicious Activity**\n\n"
        "**Signs of fraud:**\n"
        "• Emails asking for password/payment info\n"
        "• Orders you didn't place\n"
        "• Unexpected account changes\n"
        "• Suspicious charges\n\n"
        "**What to do:**\n"
        "1. Don't click suspicious links\n"
        "2. Forward suspicious emails to stop-spoofing@amazon.com\n"
        "3. Change your password immediately\n"
        "4. Contact customer service\n"
        "5. Monitor your credit card statements"
    ),
    
    # ===== GIFTS & SPECIAL SERVICES =====
    'gift': (
        "🎁 **Gift Options**\n\n"
        "**Gift wrap:** $4.99 per item (select at checkout)\n"
        "**Gift message:** Free personalized message\n"
        "**Gift receipt:** Included with gift orders (hides price)\n"
        "**Ship to multiple addresses:** Available at checkout\n\n"
        "**Gift returns:** Recipients can return gifts for store credit "
        "without seeing purchase price."
    ),
    
    # ===== SUBSCRIPTIONS =====
    'subscription': (
        "🔄 **Subscriptions & Auto-Delivery**\n\n"
        "**Subscribe & Save benefits:**\n"
        "• Up to 15% discount on eligible items\n"
        "• Free shipping on all subscriptions\n"
        "• Flexible delivery schedules\n"
        "• Cancel or modify anytime\n\n"
        "**Manage subscriptions:**\n"
        "Go to 'Your Account' → 'Subscriptions' to view, modify, or cancel."
    ),
    
    # ===== GENERAL HELP =====
    'general': (
        "ℹ️ **General Help**\n\n"
        "I'm here to help you with:\n"
        "• 🛍️ Finding products\n"
        "• 📦 Order tracking & status\n"
        "• 💰 Returns & refunds\n"
        "• 🚚 Shipping information\n"
        "• 💳 Payment methods\n"
        "• 👤 Account management\n"
        "• ⭐ Product reviews & ratings\n\n"
        "Just ask your question and I'll do my best to help!"
    ),
}

# ==============================================================================
# GREETING AND THANKS PATTERNS
# ==============================================================================
GREETING_PATTERNS = [
    'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening',
    'greetings', 'howdy', "what's up", 'whats up', 'sup'
]

THANKS_PATTERNS = [
    'thank', 'thanks', 'thx', 'ty', 'appreciate', 'grateful'
]

# ==============================================================================
# DEFAULT VALUES
# ==============================================================================
DEFAULT_MIN_RATING = 3.5
DEFAULT_MAX_PRODUCTS = 3
DEFAULT_MAX_REVIEWS_PER_PRODUCT = 5
DEFAULT_MAX_CONTEXT_TOKENS = 500
DEFAULT_SEARCH_LIMIT = 10
