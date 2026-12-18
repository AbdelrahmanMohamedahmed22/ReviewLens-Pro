# ReviewLens — دليل المناقشة بالعربي
مادة تطبيقات الذكاء الاصطناعي | Sentiment Analysis

## تقسيم الشرح المقترح لـ6 أعضاء

### 1. Introduction & Dataset
- فكرة التطبيق: تصنيف مراجعات الأفلام الإنجليزية إلى إيجابي أو سلبي.
- IMDB: 50,000 مراجعة، وبعد التنظيف 49,576 مراجعة؛ 24,695 سلبية و24,881 إيجابية.
- الكود: `load_dataset()` و`prepare_data()` في train.py.
- سؤال: لماذا Supervised Learning؟ لأن كل نص في البيانات له label معروف أثناء التدريب.
- سؤال: هل يمكن تصنيف Neutral؟ لا، الموديل ثنائي التصنيف.

### 2. Preprocessing, Splitting & TF-IDF
- الكود: `clean_review()` لإزالة HTML والروابط وتوحيد الحروف، مع الاحتفاظ بالنفي. `prepare_data()` لحذف الصفوف المكررة أو المتعارضة.
- `split_data()`: 31,728 تدريب، 7,932 تحقق، 9,916 اختبار. التقسيم stratified للحفاظ على توزيع الفئات.
- `pipeline(estimator)`: TF-IDF حتى 5,000 خاصية، unigrams وbigrams، min_df=2.
- سؤال: لماذا Pipeline؟ حتى يتعلم TF-IDF من بيانات التدريب داخل كل fold فقط ويمنع تسرب معلومات الاختبار.
- سؤال: لماذا bigrams؟ تمثيل تعبيرات مثل not good بجانب الكلمات المفردة.

### 3. Linear SVM & Tuning
- الكود: `build_candidates()`، ثم `GridSearchCV` بـ3 folds وقيم C = 0.1 و1؛ squared_hinge وdual=False.
- أفضل C=0.1؛ CV accuracy=89.00%.
- سؤال: وظيفة C؟ يتحكم في قوة التنظيم مقابل أخطاء التدريب. C الأصغر تعني تنظيمًا أقوى.
- سؤال: لماذا SVM للنصوص؟ مناسب للخصائص عالية الأبعاد والمتناثرة الناتجة عن TF-IDF.
- نتيجة: Tuned Linear SVM أفضل موديل حسب Validation 88.79%، والاختبار 89.68%.

### 4. Decision Tree & Random Forest
- الكود: `DecisionTreeClassifier` و`RandomForestClassifier` داخل build_candidates.
- GridSearch للشجرة: criterion Gini أو Entropy، max_depth 10 أو 20.
- أفضل شجرة: Gini وعمق 20 (نفس إعدادات الشجرة الأساسية). Test 74.46%.
- Random Forest: 80 شجرة، bootstrap=True، max_depth=30، max_features=sqrt؛ Test 83.43% وOOB 82.10%.
- سؤال: لماذا max_depth؟ للتحكم في تعقيد الشجرة وتقليل خطر overfitting.
- سؤال: OOB؟ تقييم داخلي باستخدام العينات التي لم تدخل في عينة bootstrap الخاصة بالشجرة؛ لا يغني عن الاختبار النهائي.

### 5. Hard Voting & Model Comparison
- الكود: `VotingClassifier(..., voting="hard")` داخل build_candidates، ثم `fit_and_compare()`.
- المكونات: Logistic Regression وMultinomial Naive Bayes وTuned Linear SVM.
- كل موديل يصوت بتصنيف؛ القرار بالأغلبية (صوتان أو ثلاثة).
- Hard Voting: Validation 88.74% وTest 89.61%؛ لم يتفوق على SVM.
- سؤال: هل Ensemble دائمًا الأفضل؟ لا، القرار التجريبي حسب Validation وليس افتراضًا.
- سؤال: لماذا Hard بدل Soft؟ لأن LinearSVC لا يوفر احتمالات predict_proba افتراضيًا.

### 6. Evaluation, Interface & Limitations
- الكود: `evaluate()`، `fit_and_compare()`، `save_results()`، `predict_review()` داخل train.py ثم app.py.
- اخترنا أفضل موديل على Validation فقط ثم أعدنا تدريب المرشحين على Development (Train + Validation) وقسنا Test منفصلًا.
- Accuracy = عدد التصنيفات الصحيحة / إجمالي النصوص. Macro F1 هو متوسط F1 للفئتين بأوزان متساوية.
- Confusion Matrix للموديل المختار: 4,364 سلبي صحيح، 575 سلبي صُنّف إيجابيًا، 448 إيجابي صُنّف سلبيًا، 4,529 إيجابي صحيح. 8,893 نتيجة صحيحة من 9,916.
- أثناء العرض: شغّل التطبيق ثم اختبر Positive وNegative، وبعدها اختر Hard Voting واعرض التصويت، ثم Model comparison.
- سؤال: لماذا لا نعيد التدريب عند تشغيل التطبيق؟ نستخدم Pipeline والموديلات المحفوظة بواسطة joblib.
- الحدود: اللغة الإنجليزية وتقييمات الأفلام؛ قد يخطئ في السخرية، المشاعر المختلطة، أو النص خارج مجال التدريب.

## جملة افتتاحية للمناقشة
We built a binary movie-review sentiment classifier using several supervised learning methods. We compared linear SVM, decision trees and ensemble methods using a separate validation set, and tested the selected approach on an unseen test set. The best model was the tuned linear SVM, with 89.68% test accuracy.

## قبل التسليم
- اتأكد من تعليمات الدكتورة بخصوص إعادة استخدام تطوير مشروع NLP، وأضف أسماء أعضاء الفريق لو مطلوبة.
- لا ترفع .venv أو ملفات البيانات السرية أو مجلدات الكاش.
- لا تعرض نتائج smoke tests على أنها دقة IMDB.


## إضافة للمناقشة: Review Analytics (Member 6)
- بدل تصنيف مراجعة واحدة، نرفع CSV ونختار عمود النصوص والموديل ثم Analyze all reviews.
- نطبق نفس التنظيف والـTF-IDF المدرب على البيانات سابقًا. الكود في batch_analysis.py: read_reviews_csv، analyze_batch، summarize_batch، report_csv.
- التطبيق يعرض العدد والنسبة الإيجابية والسلبية ويصنف دفعة واحدة. يمكن فلترة الشكاوى وتحميل CSV. لا يوجد تدريب جديد.
- نتيجة أمثلة العرض المخصصة: 12 مراجعة، 7 إيجابية، 5 سلبية، 58.3% positive من المصنفة. النسبة ليست دقة الموديل (89.68% على اختبار IMDB).
- سؤال: ما فائدة التطبيق؟ يوفر وقت فرز آراء الجمهور ويحدد المراجعات السلبية التي تحتاج فحصًا بشريًا.
- سؤال: لماذا لا نعتبر كل Negative شكوى مؤكدة؟ هذه توقعات وليست مراجعة بشرية، وقد يخطئ الموديل.
- سؤال: هل يحلل بيانات شركات خارج مجال الأفلام بنفس الدقة؟ يلزم تقييم منفصل على المجال المستهدف.
