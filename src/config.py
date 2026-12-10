"""Cấu hình trung tâm cho MyTravelHelper (Đa ngôn ngữ Anh-Việt: mDeBERTa-v3 + Google Translate)."""

from __future__ import annotations

from dataclasses import dataclass

PRIMARY_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


@dataclass(frozen=True)
class ModelSpec:
    """Thông tin mô tả mô hình Hugging Face cục bộ."""

    key: str
    repo_id: str
    pipeline_task: str
    hub_tag: str
    languages: str
    parameters: str
    approx_size_mb: float
    architecture: str
    rationale: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "zero_shot": ModelSpec(
        key="zero_shot",
        repo_id=PRIMARY_MODEL_ID,
        pipeline_task="zero-shot-classification",
        hub_tag="zero-shot-classification",
        languages="Tiếng Việt (vi) và 100 ngôn ngữ đa ngôn ngữ (XNLI)",
        parameters="278M (86M backbone + 192M embeddings)",
        approx_size_mb=531.8,
        architecture="DebertaV2ForSequenceClassification (mDeBERTa-v3-base XNLI 2.7M)",
        rationale=(
            "Mô hình đa ngôn ngữ mDeBERTa-v3-base được huấn luyện trên 2,7 triệu cặp NLI "
            "(bao gồm bộ XNLI tiếng Việt). Một mô hình duy nhất (~532 MB) đảm nhiệm đồng thời "
            "cảm xúc tiếng Việt, phân tích cảm xúc theo khía cạnh (ABSA), phân loại ý định và "
            "phát hiện chủ đề—chạy tốt trên CPU và cực kỳ an toàn trong giới hạn ~2,7 GB RAM "
            "của Streamlit Community Cloud."
        ),
    ),
}

FALLBACK_TRANSLATION_MODELS: dict[str, ModelSpec] = {
    "opus_vi_en": ModelSpec(
        key="opus_vi_en",
        repo_id="Helsinki-NLP/opus-mt-vi-en",
        pipeline_task="translation_vi_to_en",
        hub_tag="translation",
        languages="Tiếng Việt -> Tiếng Anh (vi -> en)",
        parameters="~75M (MarianMT)",
        approx_size_mb=289.0,
        architecture="MarianMTModel (Transformer Seq2Seq)",
        rationale=(
            "Mô hình dịch cục bộ nhẹ dùng làm dự phòng (fallback) khi dịch vụ googletrans "
            "bị giới hạn tốc độ (HTTP 403/429) hoặc mất kết nối mạng."
        ),
    ),
    "opus_en_vi": ModelSpec(
        key="opus_en_vi",
        repo_id="Helsinki-NLP/opus-mt-en-vi",
        pipeline_task="translation_en_to_vi",
        hub_tag="translation",
        languages="Tiếng Anh -> Tiếng Việt (en -> vi)",
        parameters="~75M (MarianMT)",
        approx_size_mb=289.0,
        architecture="MarianMTModel (Transformer Seq2Seq)",
        rationale=(
            "Mô hình dịch cục bộ nhẹ chiều Anh -> Việt dùng làm fallback tự động cho "
            "module src/translator.py khi không gọi được Google Translate."
        ),
    ),
}


@dataclass(frozen=True)
class AspectSpec:
    """Khía cạnh đánh giá du lịch cho bài toán ABSA tiếng Việt."""

    key: str
    label: str
    icon: str
    nli_label: str
    keywords: tuple[str, ...]


TRAVEL_ASPECTS: tuple[AspectSpec, ...] = (
    AspectSpec(
        key="rooms",
        label="Phòng nghỉ & Tiện nghi ngủ",
        icon="🛏️",
        nli_label="chất lượng phòng khách sạn, giường ngủ và sự thoải mái",
        keywords=(
            "phòng", "phòng ốc", "giường", "nệm", "đệm", "gối", "ban công",
            "hướng biển", "view", "rộng rãi", "chật", "chật chội", "ồn", "ồn ào",
            "yên tĩnh", "cách âm", "máy lạnh", "điều hòa", "phòng tắm", "nhà tắm",
        ),
    ),
    AspectSpec(
        key="service",
        label="Nhân viên & Dịch vụ",
        icon="🛎️",
        nli_label="dịch vụ chăm sóc khách hàng và thái độ phục vụ của nhân viên",
        keywords=(
            "nhân viên", "lễ tân", "phục vụ", "dịch vụ", "chủ nhà", "quản lý",
            "tiếp viên", "thân thiện", "nhiệt tình", "chu đáo", "lịch sự", "niềm nở",
            "thô lỗ", "khó chịu", "thái độ", "nhận phòng", "trả phòng", "check-in",
        ),
    ),
    AspectSpec(
        key="price",
        label="Giá cả & Đáng tiền",
        icon="💰",
        nli_label="giá cả, chi phí và mức độ đáng đồng tiền",
        keywords=(
            "giá", "giá cả", "mức giá", "chi phí", "đắt", "đắt đỏ", "mắc", "hơi đắt",
            "quá đắt", "giá quá cao", "giá cao", "rẻ", "hợp lý", "bình dân", "phải chăng",
            "đáng tiền", "phụ thu", "phí", "hoàn tiền", "tiền cọc",
        ),
    ),
    AspectSpec(
        key="food",
        label="Ẩm thực & Bữa ăn",
        icon="🍽️",
        nli_label="đồ ăn, bữa sáng buffet và nhà hàng ẩm thực",
        keywords=(
            "đồ ăn", "thức ăn", "bữa sáng", "ăn sáng", "bữa tối", "bữa trưa",
            "buffet", "tiệc tự chọn", "nhà hàng", "món ăn", "món", "ẩm thực", "cà phê", "hải sản",
            "ngon", "tươi ngon", "nhạt nhẽo", "nguội", "thực đơn", "quán ăn",
        ),
    ),
    AspectSpec(
        key="cleanliness",
        label="Vệ sinh & Sạch sẽ",
        icon="✨",
        nli_label="sự sạch sẽ, dọn phòng và vệ sinh",
        keywords=(
            "sạch", "sạch sẽ", "không tì vết", "tinh tươm", "gọn gàng", "ngăn nắp", "bẩn", "dơ",
            "ố vàng", "bụi", "mùi hôi", "ẩm mốc", "hôi", "vệ sinh", "dọn phòng",
            "khăn tắm", "ga giường", "nhà vệ sinh",
        ),
    ),
    AspectSpec(
        key="location",
        label="Vị trí & Di chuyển",
        icon="📍",
        nli_label="vị trí địa lý, khu vực xung quanh và sự thuận tiện đi lại",
        keywords=(
            "vị trí", "trung tâm", "gần biển", "sát biển", "phố cổ", "chợ đêm",
            "nhà ga", "đi bộ", "gần", "xa trung tâm", "hẻo lánh", "thuận tiện",
            "tiện đi lại", "ngay cạnh", "tọa lạc",
        ),
    ),
    AspectSpec(
        key="amenities",
        label="Wi-Fi & Tiện ích",
        icon="🏊",
        nli_label="mạng wifi, hồ bơi, spa và tiện ích khách sạn",
        keywords=(
            "wifi", "wi-fi", "mạng", "internet", "hồ bơi", "bể bơi", "spa",
            "phòng gym", "thang máy", "bãi đỗ xe", "chỗ đậu xe", "tiện ích",
            "cơ sở vật chất", "sân thượng",
        ),
    ),
    AspectSpec(
        key="transportation",
        label="Chuyến bay & Phương tiện",
        icon="✈️",
        nli_label="chuyến bay, hãng hàng không, hành lý và xe đưa đón sân bay",
        keywords=(
            "chuyến bay", "máy bay", "hãng bay", "hàng không", "sân bay",
            "xe đưa đón", "taxi", "tàu hỏa", "xe buýt", "hành lý", "trễ chuyến",
            "delay", "chỗ để chân", "lên máy bay",
        ),
    ),
)


@dataclass(frozen=True)
class IntentSpec:
    """Ý định yêu cầu của khách du lịch."""

    key: str
    label: str
    icon: str
    nli_hypothesis: str
    assistant_action: str
    keywords: tuple[str, ...] = ()


USER_INTENTS: tuple[IntentSpec, ...] = (
    IntentSpec(
        key="flight_booking",
        label="Đặt vé máy bay",
        icon="✈️",
        nli_hypothesis="tìm kiếm hoặc đặt vé máy bay cho chuyến đi",
        assistant_action="Tra cứu lịch bay, so sánh giá vé giữa các hãng hàng không và xác nhận ngày đi/về.",
        keywords=("vé máy bay", "máy bay", "chuyến bay", "bay", "khứ hồi", "một chiều", "hãng bay", "vietnam airlines", "vietjet", "bamboo"),
    ),
    IntentSpec(
        key="hotel_booking",
        label="Đặt phòng khách sạn & Lưu trú",
        icon="🏨",
        nli_hypothesis="tìm kiếm hoặc đặt phòng khách sạn, resort hay homestay",
        assistant_action="Lọc danh sách khách sạn/resort theo điểm đến, ngày nhận phòng, số khách và ngân sách.",
        keywords=("khách sạn", "phòng khách sạn", "đặt phòng", "resort", "homestay", "nhà nghỉ", "lưu trú", "mỗi đêm", "/đêm"),
    ),
    IntentSpec(
        key="dining_recommendation",
        label="Gợi ý nhà hàng & Ẩm thực",
        icon="🍜",
        nli_hypothesis="tìm nhà hàng, quán ăn ngon hoặc đặc sản địa phương",
        assistant_action="Đề xuất các nhà hàng, quán ăn địa phương uy tín phù hợp khẩu vị và khu vực tham quan.",
        keywords=("nhà hàng", "quán ăn", "ăn uống", "đặc sản", "món ngon", "ăn tối", "ăn trưa", "hải sản", "quán cà phê", "ẩm thực"),
    ),
    IntentSpec(
        key="itinerary_planning",
        label="Lên lịch trình & Tham quan",
        icon="🗺️",
        nli_hypothesis="lên lịch trình du lịch, địa điểm tham quan hoặc tour trong ngày",
        assistant_action="Xây dựng lịch trình tham quan chi tiết từng ngày, gom nhóm các điểm đến gần nhau.",
        keywords=("lịch trình", "tham quan", "địa điểm", "chơi gì", "đi đâu", "tour", "khám phá", "danh lam", "kế hoạch du lịch"),
    ),
    IntentSpec(
        key="local_transport",
        label="Thuê xe & Di chuyển nội địa",
        icon="🚆",
        nli_hypothesis="thuê xe tự lái, xe đưa đón sân bay hoặc tàu xe di chuyển",
        assistant_action="So sánh dịch vụ thuê xe, xe đưa đón sân bay, tàu hỏa và phương tiện công cộng.",
        keywords=("thuê xe", "xe máy", "xe đưa đón", "tàu hỏa", "xe khách", "limousine", "ra sân bay", "di chuyển"),
    ),
    IntentSpec(
        key="travel_info_visa_weather",
        label="Thị thực (Visa), Thời tiết & Thủ tục",
        icon="🛂",
        nli_hypothesis="hỏi thông tin xin visa, hộ chiếu hoặc thời tiết khí hậu điểm đến",
        assistant_action="Kiểm tra quy định miễn/xin thị thực (visa), hạn hộ chiếu và dự báo thời tiết theo mùa.",
        keywords=("visa", "thị thực", "hộ chiếu", "thời tiết", "khí hậu", "mùa thu", "mùa đông", "mùa mưa", "nhiệt độ", "thủ tục nhập cảnh", "công dân"),
    ),
    IntentSpec(
        key="modify_cancel_booking",
        label="Hủy hoặc Đổi đặt chỗ",
        icon="🔄",
        nli_hypothesis="hủy đặt phòng, hoàn tiền hoặc thay đổi lịch đặt chỗ hiện có",
        assistant_action="Tra cứu mã đặt chỗ, kiểm tra chính sách hoàn/hủy và hỗ trợ đổi lịch hoặc hoàn tiền.",
        keywords=("hủy", "hủy phòng", "hủy vé", "hoàn tiền", "đổi lịch", "đổi ngày", "thay đổi đặt phòng", "hoàn vé"),
    ),
    IntentSpec(
        key="budget_cost_inquiry",
        label="Ước tính chi phí & Ngân sách",
        icon="💵",
        nli_hypothesis="ước tính tổng chi phí chuyến đi, ngân sách hoặc đổi ngoại tệ",
        assistant_action="Ước tính chi phí lưu trú, ăn uống, đi lại và vé tham quan theo ngân sách dự kiến.",
        keywords=("chi phí bao nhiêu", "tổng chi phí", "ngân sách", "đổi tiền", "tỷ giá", "hết bao nhiêu tiền"),
    ),
)


@dataclass(frozen=True)
class TopicSpec:
    """Chủ đề nhắc đến trong bài đánh giá du lịch."""

    key: str
    label: str
    icon: str
    nli_label: str
    keywords: tuple[str, ...]


REVIEW_TOPICS: tuple[TopicSpec, ...] = (
    TopicSpec(
        key="accommodation_rooms",
        label="Lưu trú & Phòng nghỉ",
        icon="🛏️",
        nli_label="phòng nghỉ khách sạn, giường ngủ và nơi lưu trú",
        keywords=("phòng", "giường", "khách sạn", "resort", "homestay", "biệt thự", "villa", "phòng tắm"),
    ),
    TopicSpec(
        key="food_dining",
        label="Ẩm thực & Nhà hàng",
        icon="🍽️",
        nli_label="đồ ăn, bữa sáng buffet, nhà hàng và ẩm thực",
        keywords=("đồ ăn", "thức ăn", "bữa sáng", "ăn sáng", "buffet", "nhà hàng", "món ăn", "hải sản", "cà phê"),
    ),
    TopicSpec(
        key="customer_service",
        label="Dịch vụ & Thái độ nhân viên",
        icon="🛎️",
        nli_label="dịch vụ khách hàng, lễ tân và thái độ phục vụ của nhân viên",
        keywords=("nhân viên", "lễ tân", "phục vụ", "dịch vụ", "thân thiện", "nhiệt tình", "chu đáo", "chủ nhà"),
    ),
    TopicSpec(
        key="pricing_value",
        label="Giá cả & Chi phí",
        icon="💰",
        nli_label="giá phòng, chi phí đắt rẻ và mức độ đáng tiền",
        keywords=("giá", "giá cả", "đắt", "đắt đỏ", "rẻ", "hợp lý", "phải chăng", "đáng tiền", "chi phí", "phụ thu"),
    ),
    TopicSpec(
        key="location_transit",
        label="Vị trí & Thuận tiện đi lại",
        icon="📍",
        nli_label="vị trí trung tâm, gần biển và sự thuận tiện di chuyển",
        keywords=("vị trí", "trung tâm", "gần biển", "sát biển", "phố cổ", "chợ đêm", "đi bộ", "thuận tiện", "gần"),
    ),
    TopicSpec(
        key="cleanliness_hygiene",
        label="Vệ sinh & Độ sạch sẽ",
        icon="✨",
        nli_label="vệ sinh phòng ốc, sự sạch sẽ và dọn phòng",
        keywords=("sạch", "sạch sẽ", "bẩn", "dơ", "ố vàng", "mùi hôi", "vệ sinh", "dọn phòng", "khăn tắm"),
    ),
    TopicSpec(
        key="facilities_amenities",
        label="Cơ sở vật chất & Tiện ích",
        icon="🏊",
        nli_label="mạng wifi, hồ bơi, thang máy và tiện ích nội khu",
        keywords=("wifi", "wi-fi", "mạng", "hồ bơi", "bể bơi", "spa", "gym", "thang máy", "tiện ích"),
    ),
    TopicSpec(
        key="sightseeing_activities",
        label="Tham quan & Hoạt động giải trí",
        icon="🏛️",
        nli_label="tham quan danh lam thắng cảnh, tour trải nghiệm và vui chơi",
        keywords=("tham quan", "tour", "bãi biển", "lặn biển", "chùa", "bảo tàng", "hướng dẫn viên", "trải nghiệm"),
    ),
    TopicSpec(
        key="flights_transfers",
        label="Chuyến bay & Đưa đón sân bay",
        icon="✈️",
        nli_label="chuyến bay, hãng hàng không, hành lý và xe sân bay",
        keywords=("chuyến bay", "máy bay", "hãng bay", "sân bay", "hành lý", "trễ chuyến", "delay", "xe đưa đón"),
    ),
)


SAMPLE_REVIEWS: dict[str, str] = {
    "Resort Đà Nẵng (Phòng/Nhân viên tốt, Giá buffet & Wi-Fi tệ)": (
        "Gia đình mình nghỉ 4 đêm tại khu nghỉ dưỡng biển ở Đà Nẵng. Phòng hướng biển cực kỳ sạch sẽ và rộng rãi, "
        "nhân viên lễ tân rất thân thiện và nhiệt tình khi nhận phòng. Vị trí sát biển nên đi bộ ra chợ đêm rất thuận tiện. "
        "Tuy nhiên, bữa sáng buffet quá đắt đỏ so với thực đơn ít ỏi, và mạng Wi-Fi trong phòng thì cực kỳ chậm."
    ),
    "Homestay Hội An tuyệt vời (Tích cực)": (
        "Kỳ nghỉ tại Hội An thật sự tuyệt vời ngoài mong đợi! Phòng ốc tinh tươm và yên tĩnh, "
        "chủ nhà cực kỳ chu đáo hướng dẫn các điểm tham quan phố cổ, còn bữa sáng truyền thống thì rất ngon "
        "mà giá cả lại vô cùng hợp lý."
    ),
    "Trải nghiệm chuyến bay trễ gây thất vọng (Tiêu cực)": (
        "Trải nghiệm quá tệ trên chuyến bay từ Hà Nội đi Phú Quốc. Chuyến bay bị trễ chuyến suốt 4 tiếng đồng hồ, "
        "nhân viên mặt đất có thái độ thô lỗ không hỗ trợ khách, chỗ ngồi chật chội và hãng còn thu phí hành lý quá đắt."
    ),
    "Khách sạn trung tâm (Vị trí đẹp nhưng vệ sinh kém)": (
        "Khách sạn nằm ngay trung tâm Quận 1 nên đi bộ tham quan rất thuận tiện và mức giá khá rẻ. "
        "Đáng tiếc là nhà vệ sinh có mùi hôi khó chịu, khăn tắm bị ố vàng và thang máy chờ rất lâu."
    ),
}


SAMPLE_USER_REQUESTS: dict[str, str] = {
    "Đặt vé máy bay khứ hồi": (
        "Tìm giúp mình vé máy bay khứ hồi từ TP. Hồ Chí Minh đi Đà Nẵng của Vietnam Airlines "
        "khởi hành ngày 15/5 cho 2 người lớn dưới 3 triệu đồng."
    ),
    "Đặt phòng khách sạn phố cổ Hà Nội": (
        "Gợi ý giúp mình một khách sạn yên tĩnh gần Phố Cổ tại Hà Nội từ ngày 20/12 đến 24/12 "
        "cho gia đình 4 người với ngân sách khoảng 1.500.000 VNĐ/đêm."
    ),
    "Lên lịch trình tham quan & Ẩm thực Đà Lạt": (
        "Lên giúp mình lịch trình tham quan 3 ngày 2 đêm tại Đà Lạt, và gợi ý các quán ăn đặc sản ngon cho bữa tối."
    ),
    "Hủy đặt phòng khách sạn": (
        "Mình cần hủy đặt phòng khách sạn tên Nguyễn Văn An tại Vinpearl Resort ở Nha Trang "
        "vào thứ Sáu tuần sau và kiểm tra xem có được hoàn tiền đầy đủ không."
    ),
    "Hỏi thủ tục Visa & Thời tiết Hàn Quốc": (
        "Công dân Việt Nam đi du lịch Hàn Quốc vào tháng 10 có cần xin visa không, và thời tiết ở Seoul mùa thu như thế nào?"
    ),
}

SAMPLE_MULTILINGUAL_REVIEWS: dict[str, str] = {
    **SAMPLE_REVIEWS,
    "[English] Da Nang Beach Resort (Mixed Review)": (
        "Our ocean-view room was spotless and spacious, and the reception staff were super friendly and helpful. "
        "The beachfront location is very convenient for walking to the night market. "
        "However, the breakfast buffet was overpriced with limited dishes, and the Wi-Fi in the room was terribly slow."
    ),
    "[English] Delayed Flight Experience (Negative)": (
        "Terrible experience on my flight from Hanoi to Phu Quoc. The flight was delayed for 4 hours, "
        "the airline staff were rude and unhelpful, and baggage fees were way too expensive."
    ),
    "[English] Hoi An Boutique Homestay (Positive)": (
        "An unforgettable stay in Hoi An! The room was sparkling clean and quiet, "
        "the host gave wonderful sightseeing tips, and the traditional breakfast was delicious at a very reasonable price."
    ),
}

SAMPLE_MULTILINGUAL_REQUESTS: dict[str, str] = {
    **SAMPLE_USER_REQUESTS,
    "[English] Round-trip Flight Booking": (
        "Please help me find a round-trip flight from Ho Chi Minh City to Da Nang with Vietnam Airlines "
        "departing on May 15 for 2 adults under $150."
    ),
    "[English] Hanoi Old Quarter Hotel": (
        "Recommend a quiet hotel near the Old Quarter in Hanoi from December 20 to December 24 "
        "for a family of 4 with a budget around $60 per night."
    ),
    "[English] Cancel Hotel Reservation": (
        "I need to cancel my hotel reservation under the name Nguyen Van An at Vinpearl Resort in Nha Trang "
        "for next Friday and check if I can get a full refund."
    ),
}

SAMPLE_TRANSLATION_PASSAGES: dict[str, dict[str, str]] = {
    "VI -> EN: Đánh giá khu nghỉ dưỡng Đà Nẵng": {
        "src": "vi",
        "dest": "en",
        "text": (
            "Khu nghỉ dưỡng nằm sát bãi biển Mỹ Khê nên buổi sáng ngắm bình minh rất đẹp. "
            "Phòng ốc rộng rãi, sạch sẽ và đội ngũ lễ tân hỗ trợ nhận phòng cực kỳ nhiệt tình. "
            "Tuy nhiên, nhà hàng buffet buổi sáng có giá hơi cao so với số lượng món ăn."
        ),
    },
    "EN -> VI: Quy định nhận/trả phòng khách sạn": {
        "src": "en",
        "dest": "vi",
        "text": (
            "Standard check-in time is 2:00 PM and check-out time is 12:00 PM noon. "
            "Early check-in or late check-out may be arranged depending on room availability and may incur an additional fee. "
            "Guests are kindly requested to present a valid passport or national ID card upon arrival."
        ),
    },
    "VI -> EN: Lịch trình tham quan Hội An 2 ngày": {
        "src": "vi",
        "dest": "en",
        "text": (
            "Ngày 1: Khám phá Phố cổ Hội An, tham quan Chùa Cầu, thưởng thức cao lầu và thả hoa đăng trên sông Hoài vào buổi tối.\n\n"
            "Ngày 2: Đạp xe ra làng rau Trà Quế, trải nghiệm thuyền thúng tại rừng dừa Bảy Mẫu và tắm biển An Bàng trước khi ra sân bay Đà Nẵng."
        ),
    },
    "EN -> VI: Thông báo thị thực & nhập cảnh": {
        "src": "en",
        "dest": "vi",
        "text": (
            "Travelers holding a valid passport with at least six months of remaining validity can apply for an e-visa online "
            "at least 7 business days before departure. Please keep a printed copy of your hotel reservation and return flight ticket ready for immigration inspection."
        ),
    },
}
