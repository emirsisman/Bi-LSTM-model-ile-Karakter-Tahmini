Kurulan model başlangıçta 3.00 değerinde hata oranı gösteriyordu. 
Sorunun veri setinde kayma olduğu anlaşılınca source ve target diye ayrı ayrı eğitmek yerine sadece target veri setini eğittim.
Source veri setini kullanmak yerine bir fonksiyon üzerinde kendimiz cümlelere "_" işareti koydurup eğitime yolluyorum.
Model en sonunda 0.09 seviyesinde bir hata oranı gösterip iyi bir başarı gösterdi.
Veri seti Türkiyedeki haber sitelerindeki haberlerin cümlelerini içerdiğinden başka bir cümle girdiğimiz zaman doğru tahminde bulunmasa da kendi mantığıyla bir karakter
tanımlıyor.
Örneğin;
"selam ben emir" cümlesini --> input olarak bu şekilde girdiğimizde = "_elam b_n e_ir" 
output --> "selam bin edir" diye çıkarmıştır.
Aynı şekilde kendi txt dosyası içinden bir cümleyi input olarak girdiğimizde hedef cümle = "türkiye ulaşım ağında çok gelişti";
input --> "t_rk_ye u_aşı_ a_ında ç_k ge_iş_i"
output --> "türkiye ulaşım ayında çok gelişti"
şeklinde başarım göstermiştir.
