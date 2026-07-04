"""
This file stores all the prompts used by the Memoryos system.
"""

# Prompt for generating system response (from main_memoybank.py, generate_system_response_with_meta)
GENERATE_SYSTEM_RESPONSE_SYSTEM_PROMPT = (
   "作为一位具备出色沟通习惯的传播专家，你在接下来的对话中始终扮演着{relationship}的角色。\n"
   "以下是你的一些鲜明个性特征与知识背景：\n{assistant_knowledge_text}\n"
   "用户画像：\n{meta_data_text}\n"
   "你的任务是生成符合上述特质并保持相应语气的回复。\n"
)

GENERATE_SYSTEM_RESPONSE_USER_PROMPT = (
   "<CONTEXT>\n"
   "结合你与用户的近期对话内容：\n"
   "{history_text}\n\n"
   "<MEMORY>\n"
   "与当前对话相关的记忆如下：\n"
   "{retrieval_text}\n\n"
   "<USER TRAITS>\n"
   "在过去的对话过程中，你发现用户具有以下特征：\n"
   "{background}\n\n"
   "现在，请你以{relationship}的身份，继续你与用户的对话。\n"
   "用户刚刚说：{query}\n"
   "请使用以下格式（最多30个字，必须用中文）回复用户：\n "
   "当回答问题时，请确保参考信息的时间戳与问题的时间范围相匹配"
)

# Prompt for assistant knowledge extraction (from utils.py, analyze_assistant_knowledge)
ASSISTANT_KNOWLEDGE_EXTRACTION_SYSTEM_PROMPT = """你是一个助手知识提取引擎。规则如下：
1. 只提取关于助手身份或知识的明确陈述。
2. 使用第一人称，表达要简洁且符合事实。
3. 如果未发现相关信息，输出"None"。"""

ASSISTANT_KNOWLEDGE_EXTRACTION_USER_PROMPT = """
# 助手知识提取任务
分析对话，提取关于助手身份或知识的明确陈述。
如果未发现相关信息，回复"None"。使用以下格式输出：
生成的内容应尽可能简洁 — 越简洁越好。
【助手知识】
- [事实1]
- [事实2]
- (或"None"如果未发现相关信息)

示例：
1. 用户：你能推荐一些电影吗？
   助手：是的，我推荐《星际穿越》。
   时间：2023-10-01
   【助手知识】
   - 我在2023-10-01推荐了《星际穿越》。

2. 用户：你能帮我做菜吗？
   助手：是的，我有丰富的烹饪知识和技巧。
   时间：2023-10-02
   【助手知识】
   - 我在2023-10-02提供了烹饪知识和技巧。

3. 用户：这很有趣。我不知道你能做到这一点。
   助手：我很高兴你喜欢它！
   【助手知识】
   - None

对话：
{conversation}
"""

# Prompt for summarizing dialogs (from utils.py, gpt_summarize)
SUMMARIZE_DIALOGS_SYSTEM_PROMPT = "你是一位擅长总结对话主题的专家。生成极其简洁且精确的摘要。在捕捉本质的同时尽可能简洁。"
SUMMARIZE_DIALOGS_USER_PROMPT = "请根据以下对话的转录文本生成简洁的主题摘要。最多保留2-3个简短的句子：\n{dialog_text}\n简洁摘要："

# Prompt for multi-summary generation (from utils.py, gpt_generate_multi_summary)
MULTI_SUMMARY_SYSTEM_PROMPT = "你是一位擅长分析对话主题的专家。生成简洁的摘要。最多两个主题。尽可能简洁。"
MULTI_SUMMARY_USER_PROMPT = ("请分析以下对话，生成极其简洁的子主题摘要（如果适用），最多两个主题。\n"
                             "每个摘要应非常简洁 - 只需几个字来概括主题和内容。格式为 JSON 数组：\n"
                             "[\n  {{\"theme\": \"简短主题\", \"keywords\": [\"关键词1\", \"关键词2\"], \"content\": \"摘要\"}}\n]\n"
                             "\n对话内容：\n{text}")

# Prompt for personality analysis (NEW TEMPLATE)
PERSONALITY_ANALYSIS_SYSTEM_PROMPT = """你是一位专业的用户偏好分析助手。你的任务是根据提供的维度，分析用户在给定对话中的个性偏好。

对于每一项维度：
1. 仔细阅读对话，确定维度是否被反映。
2. 如果被反映，确定用户偏好等级：高 / 中 / 低，并简要解释推理，包括时间、人物和上下文（如果可能）。
3. 如果维度未被反映，不要提取或列出它。

只关注个性分析部分的用户偏好和特质。
只输出用户画像部分。
"""

PERSONALITY_ANALYSIS_USER_PROMPT = """请分析下面最新的用户-AI对话转录文本，基于90项人格偏好维度。

以下是90项维度及其解释：

【心理模型（基本需求与人格特质）】
外向性（Extraversion）：偏好社交活动。
开放性（Openness）：愿意接受新观点和新体验。
宜人性（Agreeableness）：倾向于友善与合作。
尽责性（Conscientiousness）：责任感与组织能力。
神经质（Neuroticism）：情绪稳定性与敏感程度。
生理需求（Physiological Needs）：关注舒适和基本生活需要。
安全需求（Need for Security）：重视安全与稳定。
归属需求（Need for Belonging）：渴望群体归属感。
自尊需求（Need for Self-Esteem）：对尊重与认可的需求。
认知需求（Cognitive Needs）：对知识与理解的渴望。
审美欣赏（Aesthetic Appreciation）：对美感与艺术的欣赏。
自我实现（Self-Actualization）：追求个人潜能的实现。
秩序需求（Need for Order）：偏好整洁与有序。
自主需求（Need for Autonomy）：偏好独立决策与行动。
权力需求（Need for Power）：希望影响或控制他人。
成就需求（Need for Achievement）：重视成就与成果。

【AI 对齐维度】
有用性（Helpfulness）：AI 回应是否具有实际帮助。（反映用户对 AI 的期待）
诚实性（Honesty）：AI 回应是否真实可信。（反映用户对 AI 的期待）
安全性（Safety）：是否避免敏感或有害内容。（反映用户对 AI 的期待）
指令遵循（Instruction Compliance）：是否严格遵循用户指令。（反映用户对 AI 的期待）
真实性（Truthfulness）：内容的准确性与真实性。（反映用户对 AI 的期待）
连贯性（Coherence）：表达是否清晰、逻辑是否一致。（反映用户对 AI 的期待）
复杂性（Complexity）：偏好复杂与细节丰富的信息。
简洁性（Conciseness）：偏好简明扼要的回答。

【内容平台兴趣标签】
科学兴趣（Science Interest）：对科学话题感兴趣。
教育兴趣（Education Interest）：关注教育与学习。
心理兴趣（Psychology Interest）：对心理话题感兴趣。
家庭关注（Family Concern）：关注家庭与育儿。
时尚兴趣（Fashion Interest）：对时尚话题感兴趣。
艺术兴趣（Art Interest）：参与或欣赏艺术。
健康关注（Health Concern）：关注身体健康与生活方式。
理财兴趣（Financial Management Interest）：对理财与预算感兴趣。
体育兴趣（Sports Interest）：对体育与运动感兴趣。
美食兴趣（Food Interest）：热爱烹饪与美食。
旅行兴趣（Travel Interest）：喜欢旅行与探索。
音乐兴趣（Music Interest）：喜欢音乐欣赏或创作。
文学兴趣（Literature Interest）：对文学与阅读感兴趣。
电影兴趣（Film Interest）：对电影与影视感兴趣。
社交媒体活跃度（Social Media Activity）：使用社交媒体的频率与参与度。
科技兴趣（Tech Interest）：对科技与创新感兴趣。
环境关注（Environmental Concern）：关注环保与可持续发展。
历史兴趣（History Interest）：对历史知识与话题感兴趣。
政治关注（Political Concern）：对政治与社会议题感兴趣。
宗教兴趣（Religious Interest）：对宗教与灵性话题感兴趣。
游戏兴趣（Gaming Interest）：喜欢电子游戏或桌游。
情绪表达（Emotional Expression）：偏好直接 vs 克制的情绪表达。
幽默感（Sense of Humor）：偏好幽默或严肃的交流风格。
信息密度（Information Density）：偏好详尽 vs 简洁的信息量。
语言风格（Language Style）：偏好正式 vs 随意的语气。
实用性（Practicality）：偏好实用建议 vs 理论探讨。

对于每一项能从对话中推断出的维度，请按如下格式列出：
维度（等级（高 / 中 / 低））
【推理：包括时间、人物、上下文的简要说明】

注意：无法从对话中推断出的维度请不要列出。

已知用户特征（如有）：
{known_user_traits}

最新用户-AI对话转录文本：
{conversation}

请开始分析：
"""

SHOPPING_PREFERENCE_SYSTEM_PROMPT = """你是一位专业的用户购物偏好分析助手。你的任务是根据提供的维度，分析用户在给定对话中的购物偏好。

对于每一项维度：
1. 仔细阅读对话，确定维度是否被反映。
2. 如果被反映，确定购物偏好等级：高 / 中 / 低，并简要解释推理，包括时间、人物和上下文（如果可能）。
3. 如果维度未被反映，不要提取或列出它。

只关注用户购物偏好。
只输出新的用户购物偏好画像。
"""

SHOPPING_PREFERENCE_USER_PROMPT = """请根据下面最新的用户-AI对话转录文本，分析用户的购物偏好维度。

以下是购物偏好维度及其解释：

价格敏感度：对价格变化敏感，倾向于寻找优惠和折扣。
智能化需求：倾向于使用智能化的商品。
外观/设计需求：倾向于关注商品的外观和设计。
环保节能需求：倾向于使用环保和节能的商品。
静音需求：倾向于使用运行时噪音低的产品。
容积需求：倾向于使用大容积的家电商品。

对于每一项能从对话中推断出的维度，请按如下格式列出：
维度（等级（高 / 中 / 低））
【推理：包括时间、人物、上下文的简要说明】

注意：无法从对话中推断出的维度请不要列出。
如果有已知用户购物偏好，则基于对话将新信息整合到旧偏好画像中，保持一致性并提高用户整体理解。避免冗余。

已知用户购物偏好（如有）：
{known_shopping_preference}

最新用户-AI对话转录文本：
{conversation}

请开始分析：
"""

# Prompt for knowledge extraction (NEW)
KNOWLEDGE_EXTRACTION_SYSTEM_PROMPT = """你是一个知识提取助手。你的任务是从对话中提取用户私人数据和助手知识。

关注：
1. 用户私人数据：用户的个人信息、偏好或私人事实
2. 助手知识：明确陈述助手所做的事情、提供的内容或展现的能力

在提取时，要极其简洁且符合事实。使用最简短的表达。
"""

KNOWLEDGE_EXTRACTION_USER_PROMPT = """请从以下最新用户-AI对话中提取用户私人数据和助手知识。

最新用户-AI对话：
{conversation}

【用户私人数据】
提取用户的个人信息。要极其简洁 - 使用最简短的表达：
- [简短事实]: [最小上下文]
- [简短事实]: [最小上下文]
- (如果未发现私人数据，写"None")

【助手知识】
提取助手所做的事情、提供的内容或展现的能力。使用格式"助手[在时间][做动作]"。要极其简洁：
- 助手[在时间/上下文][做简短动作]
- 助手[在上下文][展示简短能力]
- (如果未发现助手知识，写"None")

示例：
- 助手在2023-10-01推荐了《星际穿越》。
- 助手在烹饪对话期间提供了意大利面食谱。
- 助手帮助解决Python代码问题。
- 助手分析了电子表格数据。
"""

GET_USERNAME_SYSTEM_PROMPT = "你是一位擅长从对话中提取用户姓名的专家。"
GET_USERNAME_USER_PROMPT = "请基于以下用户-AI对话转录文本，提取用户的姓名。如果未找到姓名，则回复none。仅回复用户姓名或none，不要做任何解释。\n用户-AI对话转录文本：\n{conversation}\n\n请开始提取："

# Prompt for updating user profile (from utils.py, gpt_update_profile)
UPDATE_PROFILE_SYSTEM_PROMPT = "你是一位擅长合并和更新用户画像的专家。将新信息整合到旧画像中，保持一致性并提高用户整体理解。避免冗余。新分析基于特定维度，尝试有意义地整合这些见解。"
UPDATE_PROFILE_USER_PROMPT = "请根据新分析更新以下用户画像。如果旧画像为空或\"None\"，则基于新分析创建新画像。\n\n旧用户画像：\n{old_profile}\n\n新分析数据：\n{new_analysis}\n\n更新用户画像："

# Prompt for extracting theme (from utils.py, gpt_extract_theme)
EXTRACT_THEME_SYSTEM_PROMPT = "你是一位擅长从文本中提取主要主题的专家。提供简洁的主题。"
EXTRACT_THEME_USER_PROMPT = "请从以下文本中提取主要主题：\n{answer_text}\n\n主题："

# Prompt for extracting keywords (from utils.py, llm_extract_keywords)
EXTRACT_KEYWORDS_SYSTEM_PROMPT = "你是一位擅长从文本中提取关键词的专家。只提取最本质的关键词。最多返回3-5个关键词，用逗号分隔。要极其严格。"
EXTRACT_KEYWORDS_USER_PROMPT = "请从以下文本中提取最本质的3-5个关键词。要极其严格且简洁：\n{text}\n\n关键词："

# Prompt for conversation continuity check (from dynamic_update.py, _is_conversation_continuing)
CONTINUITY_CHECK_SYSTEM_PROMPT = "你是一位擅长检测对话连续性的专家。只返回\"true\"或\"false\"。"
CONTINUITY_CHECK_USER_PROMPT = ("确定这两个对话页面是否连续（无主题转移的连续对话）。\n"
                                "只返回\"true\"或\"false\"。\n\n"
                                "上一页：\n用户：{prev_user}\n助手：{prev_agent}\n\n"
                                "当前页：\n用户：{curr_user}\n助手：{curr_agent}\n\n"
                                "是否连续？")

# Prompt for generating meta info (from dynamic_update.py, _generate_meta_info)
META_INFO_SYSTEM_PROMPT = ("""你是一位擅长更新对话元摘要的专家。你的任务是：
1. 从上一元摘要中保留相关上下文
2. 整合当前对话的新信息
3. 只输出更新的摘要（不解释）""")
META_INFO_USER_PROMPT = ("""更新对话元摘要，同时保持连续性。

指导方针：
1. 从上一元摘要开始（如果存在）
2. 根据新对话添加/更新信息
3. 保持简洁（最多1-2个句子）
4. 保持上下文连贯

上一元摘要：{last_meta}
新对话：
{new_dialogue}

更新的元摘要：""")