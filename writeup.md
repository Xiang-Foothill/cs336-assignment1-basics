**2.1** 
- (a) '\x00', which is the null character;
- (b) The null character's string representation is '\x00' but its print representation is an empty output
- (c) It appears as nothing but it's still part of the string data. A quick example is string = "this is a test" + chr(0) + "string". print(string) gives me this is a teststring.

**takeaway** The main takeaway here is that the representing text and displaying text are seperate things and tokenizer only works with representations.

**2.2** 
- (a) a quick example can show this decently
  ```pycon
  >>> print(list('s'.encode('utf-32')))
  [255, 254, 0, 0, 115, 0, 0, 0]
  >>> print(list('s'.encode('utf-8')))
  [115]
  ```
  utf-8 makes the representation much more compact and memory-friendly.
- (b) This function assumes that each utf-8 character will exclusively take one byte. Any characters that are represented as multi-bytes are good counter examples. One example is ‘你'
- (c) any 2-byte sequence starting with 101 or 100 will break.


