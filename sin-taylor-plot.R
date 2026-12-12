x = seq(0, 4*pi, 0.01)
plot(x, sin(x), type="l", ylim=c(-2, 2))

k = 14
y = 0
for (i in 0:k){
  j = 2 * i + 1
  y = y + (-1)^i * x^j / factorial(j)
  lines(x, y, type='l', lty=2, lwd=1+i/k)
}
