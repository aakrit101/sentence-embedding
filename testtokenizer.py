import random
import string
from tokenizer.tokenizer import Tokenizer

print("\n===== LOADING TOKENIZER =====")
tok = Tokenizer()
tok.load("tokenizer.json")

print(f"Merges loaded: {len(tok.merges)}")
print(f"Vocab size:   {len(tok.vocab)}")
print(f"Special tokens: {tok.special_tokens}\n")


# ---------------------------------------------------------
# Test 1: Basic encode/decode round trip
# ---------------------------------------------------------
print("===== TEST 1: BASIC ROUND TRIP =====")
text = "Hello World! This is a tokenizer test."
decoded = tok.decode(tok.encode(text))
print("Original:", text)
print("Decoded :", decoded)
print("Match:", decoded == text, "\n")


# ---------------------------------------------------------
# Test 2: Unicode test (CJK, emojis, RTL languages)
# ---------------------------------------------------------
print("===== TEST 2: UNICODE TEST =====")
unicode_tests = [
    "नमस्ते विश्व",
    "こんにちは世界",
    "안녕하세요 세계",
    "سلام دنیا",
    "🙂😂🔥💯",
    "Это тест русского текста",
]

for t in unicode_tests:
    decoded = tok.decode(tok.encode(t))
    print(f"encoded : {tok.encode(t)}")
    print(f"decoded : {decoded}")
    print(f"{t} | Match: {decoded == t}")
print()


# ---------------------------------------------------------
# Test 3: Edge cases
# ---------------------------------------------------------
print("===== TEST 3: EDGE CASES =====")
edge_cases = [
    "",
    "   ",
    "\n\n",
    "!!!!",
    "...",
    "a",
    "aaaaaaaaaaaaaaa",
    "Hello.....world!!??"
]

for t in edge_cases:
    decoded = tok.decode(tok.encode(t))
    print(f"Input: {repr(t)} | Match: {decoded == t}")
print()


# ---------------------------------------------------------
# Test 4: Large paragraph test
# ---------------------------------------------------------
print("===== TEST 4: PARAGRAPH TEST =====")
paragraph = """Wikipedia is a free online encyclopedia, created and edited by volunteers
around the world and hosted by the Wikimedia Foundation."""

decoded = tok.decode(tok.encode(paragraph))
print("Paragraph match:", decoded == paragraph, "\n")


# ---------------------------------------------------------
# Test 5: Random noise test (stress test)
# ---------------------------------------------------------
print("===== TEST 5: RANDOM STRESS TEST =====")
for i in range(5):
    rand_text = "".join(random.choices(string.printable, k=200))
    decoded = tok.decode(tok.encode(rand_text))
    print(f"Random {i+1}: {decoded == rand_text}")
print()



#_____________________________________________________##
#Test 6: Long Paragraph test____________________
####_________________________________________________###

print("Long Paragraph Test")
long_paragraph = '''Books , as editor 
 <unk> and Native Americans . Boulder CO : South End Press . 1984 . ISBN 978 @-@ 0 @-@ <unk> @-@ 178 @-@ 9 . 
 Sharon <unk> , ed . ( 1997 ) . Islands in <unk> : The International Tribunal on the Rights of Indigenous Hawaiians . Boulder CO : South End Press . ISBN 978 @-@ 0 @-@ <unk> @-@ 568 @-@ 8 . Re @-@ released as Churchill , Ward ( 2005 ) . Sharon <unk> , ed . Islands in <unk> : The Record of the International Tribunal on the Rights of Indigenous Hawaiians . Boulder CO : South End Press . ISBN 978 @-@ 0 @-@ <unk> @-@ 738 @-@ 5 . 
 <unk> <unk> , ed . ( 2006 ) . <unk> The Crime Of Silence : Evidence Of U.S. War <unk> In Indochina . AK Press . ISBN 978 @-@ 1 @-@ <unk> @-@ 21 @-@ 5 . 
 Books , as author and co @-@ author : 
 Culture versus <unk> : Essays on <unk> in the <unk> <unk> with Elisabeth Lloyd . <unk> Press . 1984 . 
 Agents of <unk> : The FBI 's Secret Wars Against the Black Panther Party and the American Indian <unk> with Jim <unk> Wall . Boulder CO : South End Press . 1988 . ISBN 978 @-@ 0 @-@ <unk> @-@ <unk> @-@ 6 . 
 The <unk> <unk> : <unk> from the FBI 's Secret War Against Domestic <unk> with Jim <unk> Wall . Boulder CO : South End Press . 1990 . ISBN 978 @-@ 0 @-@ <unk> @-@ <unk> @-@ 2 . 
 Fantasies of the Master Race : Literature , Cinema , and the Colonization of American Indians . Common Courage Press . 1992 . ISBN 978 @-@ 0 @-@ <unk> @-@ 348 @-@ 4 . 
 Churchill , Ward ( 1992 ) . <unk> and Jim <unk> Wall , ed . <unk> of Steel : The Politics of <unk> in America ( <unk> , Politics , Culture , Theory , Vol . 4 ed . ) . <unk> Press . ISBN 978 @-@ 0 @-@ <unk> @-@ 17 @-@ 3 . Re @-@ released as Churchill , Ward ( 2004 ) . Jim <unk> Wall , ed . Politics of <unk> in the United States . AK Press . ISBN 978 @-@ 1 @-@ <unk> @-@ 12 @-@ 3 . 
 <unk> for the Land : Indigenous Resistance to <unk> , <unk> and <unk> in Contemporary North America . Common Courage Press . 1993 . ISBN 978 @-@ 1 @-@ <unk> @-@ 001 @-@ 0 . <unk> and expanded edition : <unk> for the Land : Native North American Resistance to <unk> , <unk> and Colonization . San Francisco CA : City Lights Books . 2002 . ISBN 978 @-@ 0 @-@ <unk> @-@ 415 @-@ 3 . 
 Indians Are Us ? : Culture and <unk> in Native North America . Common Courage Press . 1994 . ISBN 978 @-@ 1 @-@ <unk> @-@ <unk> @-@ 8 . 
 Since <unk> <unk> : Notes from the <unk> for American Indian Liberation . <unk> Press . 1995 . ISBN 978 @-@ 1 @-@ <unk> @-@ 03 @-@ 5 . 
 Churchill , Ward ( 1996 ) . From a Native Son : Selected Essays on <unk> 1985 – 1995 . Boulder CO : South End Press . ISBN 978 @-@ 0 @-@ <unk> @-@ <unk> @-@ 4 . 
 <unk> as <unk> : Reflections on the Role of Armed <unk> in North <unk> with Mike Ryan ( introduction by Ed Mead ) . <unk> Ring . 1998 . ISBN 978 @-@ 1 @-@ <unk> @-@ 07 @-@ 5 . 
 A Little <unk> of <unk> . San Francisco CA : City Lights Books . 1998 . ISBN 978 @-@ 0 @-@ <unk> @-@ 343 @-@ 9 . 
 <unk> Measures : The History of FBI Political <unk> . Common Courage Press . 2000 . ISBN 978 @-@ 1 @-@ <unk> @-@ <unk> @-@ 1 . 
 Acts Of Rebellion : The Ward Churchill Reader . <unk> . 2002 . ISBN 978 @-@ 0 @-@ 415 @-@ <unk> @-@ 4 . 
 <unk> of Justice : Indigenous Peoples and <unk> Law . San Francisco CA : City Lights Books . 2002 . ISBN 978 @-@ 0 @-@ <unk> @-@ <unk> @-@ 0 . 
 On the Justice of <unk> <unk> : Reflections on the <unk> of U.S. Imperial <unk> and <unk> . AK Press . 2003 . ISBN 978 @-@ 1 @-@ <unk> @-@ 79 @-@ 1 . 
 Kill the Indian , Save the Man : The <unk> Impact of American Indian Residential Schools . San Francisco CA : City Lights Books . 2004 . ISBN 978 @-@ 0 @-@ <unk> @-@ <unk> @-@ 4 . 
 Speaking Truth in the <unk> of Power : <unk> on <unk> , <unk> , and Native North America . AK Press . 2004 . ISBN 978 @-@ 1 @-@ <unk> @-@ 04 @-@ 8 . 
 To <unk> , <unk> And <unk> : The FBI 's Secret War Against The Black Panther Party . <unk> . 2005 . ISBN 978 @-@ 0 @-@ 415 @-@ <unk> @-@ 8 . 
 Articles 
 Churchill , Ward ( July – September 1992 ) . " I Am <unk> : Notes on the <unk> of the Fourth World " . Z <unk> 1 ( 3 ) . <unk> from the original on October 14 , 2007 . 
 Churchill , Ward ( 1994 ) . " Let 's <unk> the Fun Around " . First published as " <unk> Against <unk> " in Margaret Anderson and Patricia Hill ( <unk> . ) ( 1994 ) . Race , Class and Gender : An Anthology . <unk> , CA : <unk> pp. 366 – 73 . Also published under the titles " The Indian Chant and the <unk> <unk> " and " Using Indian Names as <unk> <unk> Native Americans " . 
 Churchill , Ward ( November 1998 ) . " Smoke Signals : A History of Native Americans in Cinema " . <unk> Magazine . 
 Churchill , Ward ( Winter – Spring 2003 ) . " An American Holocaust ? The Structure of <unk> " . Socialism and Democracy 17 ( 2 ) : 25 – 76 @.@ <unk> : 10 @.@ <unk> / <unk> . 
 Churchill , Ward ( Spring 2005 ) . " The <unk> of 9 @-@ 1 @-@ 1 : Reflections on History , Justice and <unk> <unk> " . Alternative Press Review 9 ( 1 ) : 45 – 56 . <unk> from the original on October 2 , 2006 . 
 Churchill , Ward ( July – August 2007 ) . " The Fourth World : <unk> for Traditional Lands and Ways of Life " . Left <unk> 25 : 25 – 29 . 
 Audio and video 
 Doing Time : The Politics of <unk> , audio CD of a lecture , recorded at the Doing Time Conference at the University of Winnipeg , September 2000 ( AK Press , 2001 , ISBN 978 @-@ 1 @-@ <unk> @-@ 47 @-@ 0 ) 
 Life In <unk> America ( AK Press , 2003 , ISBN 978 @-@ 1 @-@ <unk> @-@ 72 @-@ 2 ) 
 In A Pig 's Eye : Reflections on the Police State , <unk> , and Native America ( AK Press , 2002 , ISBN 978 @-@ 1 @-@ <unk> @-@ 50 @-@ 0 ) 
 US Off The Planet ! : An Evening In Eugene With Ward Churchill And <unk> <unk> , VHS video recorded July 17 , 2001 ( <unk> Media <unk> , 2002 ) 
 <unk> and <unk> in the American Left , 2003 audio CD recorded at an AK Press warehouse in Oakland ( AK Press Audio ) 
 Z <unk> Ward Churchill Audio August 10 , 2003 and earlier 
 Churchill <unk> About Academic Freedom – Free Speech Radio News February 9 , 2005 
 Ward Churchill Under Fire – Free Speech Radio News , February 3 , 2005 . 
 The Justice of <unk> <unk> : Ward Churchill <unk> The Pacifica Network Show , Democracy Now ! from February 18 , 2005 features extended Audio / Video exclusive interview with Churchill . 
 A Little <unk> of <unk> : <unk> U.S. <unk> <unk> to the Domestic <unk> of Indigenous Peoples " , recorded in North <unk> , Saskatchewan on March 19 , 2005 
 Debate with David Horowitz and Ward Churchill at George Washington University April 6 , 2006 
 " Full two @-@ hour audio of debate with David Horowitz " . <unk> Retrieved 2006 @-@ 07 @-@ 02 . 
 " David Horowitz vs. Ward Churchill — Round 1 " . Young Americans Foundation . Retrieved 2006 @-@ 07 @-@ 02 . Video and audio ( excerpt ) 
 " David Horowitz vs. Ward Churchill " . <unk> Retrieved 2006 @-@ 07 @-@ 02 . '''

decoded = tok.decode(tok.encode(long_paragraph))
print(tok.encode(long_paragraph))
print("Paragraph match:", decoded == long_paragraph, "\n")

# ---------------------------------------------------------
# Test 7: Speed test (optional)
# ---------------------------------------------------------
print("===== TEST 6: SPEED TEST =====")
import time

long_text = "Hello world " * 2000

start = time.time()
tok.encode(long_text)
end = time.time()

print(f"Encoding time for 2000 words: {end - start:.4f} seconds\n")

print("===== ALL TESTS COMPLETE")
