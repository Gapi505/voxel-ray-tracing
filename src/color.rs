use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorRGB {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}
#[allow(unused)]
impl ColorRGB {
    #[inline(always)]
    pub fn new(r: f32, g: f32, b: f32) -> Self{
        Self {r, g, b}
    }
    #[inline(always)]
    pub fn from_rgba_f(col: [f32;4]) -> Self{
        Self::new(col[0], col[1], col[2])
    }
    #[inline(always)]
    pub fn from_rgba_u8(col: [u8;4]) -> Self{
        let a = col[3] as f32 / 255.0;
        Self::new(col[0] as f32 / 255.0 * a, col[1] as f32 / 255.0 * a, col[2] as f32 / 255.0 * a).as_linear()
    }
    #[inline(always)]
    pub fn as_srgb(&mut self) -> Self{
        self.r = linear_to_srgb(self.r);
        self.g = linear_to_srgb(self.g);
        self.b = linear_to_srgb(self.b);
        *self
    }
    #[inline(always)]
    pub fn as_linear(&mut self) -> Self{
        self.r = srgb_to_linear(self.r);
        self.g = srgb_to_linear(self.g);
        self.b = srgb_to_linear(self.b);
        *self
    }
    #[inline(always)]
    pub fn as_gpu(&self) -> [f32;4]{
        [self.r, self.g, self.b, 1.0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorOkLab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}
#[allow(unused)]
impl ColorOkLab {
    pub fn new(l: f32, a: f32, b: f32) -> Self{
        Self {l, a, b}
    }
    pub fn as_gpu(&self) -> [f32;4]{
        [self.l, self.a, self.b, 1.0]
    }
    pub fn magnitude_squared(&self) -> f32{
        self.l*self.l +
        self.a*self.a +
        self.b*self.b 
    }
}
impl From<ColorOkLab> for ColorRGB {
    fn from(c: ColorOkLab) -> Self {
        let l_ = c.l + 0.396_337_78 * c.a + 0.215_803_76 * c.b;
        let m_ = c.l - 0.105_561_346 * c.a - 0.063_854_17 * c.b;
        let s_ = c.l - 0.089_484_18 * c.a - 1.291_485_5 * c.b;

        let l = l_*l_*l_;
        let m = m_*m_*m_;
        let s = s_*s_*s_;

        Self {
            r: 4.076_741_7 * l - 3.307_713* m + 0.230_969_94 * s,
            g: -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
            b: -0.0041960863 * l - 0.703_418_6 * m + 1.707_614_7 * s,
        }
    }
    
}
impl From<ColorRGB> for ColorOkLab{
    fn from(c: ColorRGB) -> Self {
        let l = 0.412_221_46 * c.r + 0.536_332_55 * c.g + 0.051_445_995 * c.b;
        let m = 0.211_903_5 * c.r + 0.680_699_5 * c.g + 0.107_396_96 * c.b;
        let s = 0.088_302_46 * c.r + 0.281_718_85 * c.g + 0.629_978_7 * c.b;
        let l_ = l.cbrt();
        let m_ = m.cbrt();
        let s_ = s.cbrt();
        Self{
            l: 0.210_454_26*l_ + 0.793_617_8*m_ - 0.004_072_047*s_,
            a: 1.977_998_5*l_ - 2.428_593*m_ + 0.450_593_7*s_,
            b: 0.025_904_037*l_ +0.782_771_77*m_ - 0.808_675_77*s_,
        }
        
    }
}

impl Mul<f32> for ColorRGB {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self::Output {
        Self::new(self.r * rhs, self.g * rhs, self.b * rhs)
    }
    
}
impl Div<f32> for ColorRGB {
    type Output = Self;
    fn div(self, rhs: f32) -> Self::Output {
        Self::new(self.r / rhs, self.g / rhs, self.b / rhs)
    }
    
}
impl Add<f32> for ColorRGB {
    type Output = Self;
    fn add(self, rhs: f32) -> Self::Output {
        Self::new(self.r + rhs, self.g + rhs, self.b + rhs)
    }
}
impl Sub<f32> for ColorRGB {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self::Output {
        Self::new(self.r - rhs, self.g - rhs, self.b - rhs)
    }
}
impl Mul<f32> for ColorOkLab {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self::Output {
        Self::new(self.l * rhs, self.a * rhs, self.b * rhs)
    }
    
}

impl Div<f32> for ColorOkLab {
    type Output = Self;
    fn div(self, rhs: f32) -> Self::Output {
        Self::new(self.l / rhs, self.a / rhs, self.b / rhs)
    }
    
}
impl Add<f32> for ColorOkLab {
    type Output = Self;
    fn add(self, rhs: f32) -> Self::Output {
        Self::new(self.l + rhs, self.a + rhs, self.b + rhs)
    }
}
impl Sub<f32> for ColorOkLab {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self::Output {
        Self::new(self.l - rhs, self.a - rhs, self.b - rhs)
    }
}

impl Add for ColorOkLab {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            l: self.l + rhs.l,
            a: self.a + rhs.a,
            b: self.b + rhs.b,
        }
    }
}

impl Sub for ColorOkLab {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            l: self.l - rhs.l,
            a: self.a - rhs.a,
            b: self.b - rhs.b,
        }
    }
}

impl Mul for ColorOkLab {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            l: self.l * rhs.l,
            a: self.a * rhs.a,
            b: self.b * rhs.b,
        }
    }
}

impl Div for ColorOkLab {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self {
            l: self.l / rhs.l,
            a: self.a / rhs.a,
            b: self.b / rhs.b,
        }
    }
}

// ----- RGB -----
impl Add for ColorRGB {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            r: self.r + rhs.r,
            g: self.g + rhs.g,
            b: self.b + rhs.b,
        }
    }
}

impl Sub for ColorRGB {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            r: self.r - rhs.r,
            g: self.g - rhs.g,
            b: self.b - rhs.b,
        }
    }
}

impl Mul for ColorRGB {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            r: self.r * rhs.r,
            g: self.g * rhs.g,
            b: self.b * rhs.b,
        }
    }
}

impl Div for ColorRGB {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self {
            r: self.r / rhs.r,
            g: self.g / rhs.g,
            b: self.b / rhs.b,
        }
    }
}




fn linear_to_srgb(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0/2.4) - 0.055
    }
}
fn srgb_to_linear(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}



#[cfg(test)]
mod tests {
    use super::*;
    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn ok_lab_conversion_roundtrip() {
        let original = ColorRGB::new(0.3, 0.5, 0.6);

        let converted = ColorRGB::from(ColorOkLab::from(original));

        assert!(approx_eq(original.r, converted.r, 1e-5));
        assert!(approx_eq(original.g, converted.g, 1e-5));
        assert!(approx_eq(original.b, converted.b, 1e-5));
    }
}
